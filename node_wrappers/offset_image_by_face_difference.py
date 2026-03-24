import numpy as np
import cv2
import torch
import logging

log = logging.getLogger(__name__)


def _get_face_keypoints_normalised(pose_frame, person_idx=0):
    """Extract face keypoints from a pose frame dict as normalised [0, 1] coords.

    The face_keypoints_2d field may be stored either as a flat list:
        [x1, y1, c1, x2, y2, c2, ..., x68, y68, c68]
    or as a list of 3-element lists [[x1, y1, c1], ...].

    Coordinates may already be in normalised [0, 1] space or in pixel space
    relative to canvas_width / canvas_height.  This function always returns
    coordinates normalised to [0, 1] so that faces from different canvas
    resolutions can be compared in a consistent space.

    Returns
    -------
    coords : np.ndarray of shape (N, 2) and dtype float32, or None
        Normalised (x, y) coordinates in [0, 1].
    valid_mask : np.ndarray of shape (N,) and dtype bool, or None
        True where confidence > 0.
    """
    people = pose_frame.get("people", [])
    if person_idx >= len(people):
        return None, None

    face_kps_raw = people[person_idx].get("face_keypoints_2d")
    if not face_kps_raw:
        return None, None

    kps = np.array(face_kps_raw, dtype=np.float32).reshape(-1, 3)  # (N, 3)
    if len(kps) == 0:
        return None, None

    coords = kps[:, :2]   # (N, 2) – x, y
    confs = kps[:, 2]     # (N,)
    valid_mask = confs > 0

    valid_coords = coords[valid_mask]

    # Determine whether coordinates are already normalised (all values in [0, 1])
    # or in pixel space (at least one value > 1.0).
    if len(valid_coords) > 0 and not np.all((valid_coords >= 0.0) & (valid_coords <= 1.0)):
        # Pixel space – normalise using canvas dimensions
        canvas_w = pose_frame.get("canvas_width")
        canvas_h = pose_frame.get("canvas_height")
        if canvas_w is None or canvas_h is None:
            log.warning(
                "OffsetImageByFaceDifference: pixel-space face keypoints detected "
                "but canvas_width/canvas_height are missing – cannot normalise "
                "coordinates. Skipping this frame."
            )
            return None, None
        coords = coords / np.array([canvas_w, canvas_h], dtype=np.float32)

    # coords are now in [0, 1] normalised space
    return coords, valid_mask


# Minimum number of valid shared keypoints required to estimate an affine transform.
_MIN_KEYPOINTS_FOR_AFFINE = 3

# RANSAC reprojection threshold (pixels) used when estimating the affine.
# Keypoints whose reprojection error exceeds this are treated as outliers.
_RANSAC_REPROJ_THRESHOLD = 5.0


def _compute_affine_transform(src_pts, dst_pts, valid_mask):
    """Estimate a partial affine transform (rotation + scale + translation)
    from *src_pts* to *dst_pts* using only the keypoints flagged by *valid_mask*.

    Returns the 2×3 affine matrix, or None if estimation fails.
    """
    src_valid = src_pts[valid_mask].astype(np.float32)
    dst_valid = dst_pts[valid_mask].astype(np.float32)

    if len(src_valid) < _MIN_KEYPOINTS_FOR_AFFINE:
        return None

    M, _ = cv2.estimateAffinePartial2D(
        src_valid,
        dst_valid,
        method=cv2.RANSAC,
        ransacReprojThreshold=_RANSAC_REPROJ_THRESHOLD,
    )
    return M


def _apply_affine(image_np, M, out_h, out_w):
    """Apply a 2×3 affine matrix to a float32 HWC image and return the result."""
    return cv2.warpAffine(
        image_np,
        M,
        (out_w, out_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0.0,
    )


class OffsetImageByFaceDifference:
    """Warp a source image so that the face in the source pose aligns with the
    face in the target pose.

    Useful when a diffusion process generates an image whose pose is close but
    not identical to the source pose: copying the source face directly would
    introduce a visible offset.  This node estimates the similarity transform
    (rotation + uniform scale + translation) that maps the source face
    keypoints onto the target face keypoints and applies that transform to the
    full source image.

    If either the source or the target pose frame contains no face keypoints,
    the corresponding source image is passed through unchanged.

    Coordinate handling
    -------------------
    Source and target poses may have been detected at different resolutions
    (different canvas_width / canvas_height).  To avoid a spurious scale and
    offset in the estimated transform, each pose's face keypoints are first
    normalised to [0, 1] using their own canvas dimensions, then scaled to the
    actual image's pixel space before the affine is computed and applied.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source_pose_kps": ("POSE_KEYPOINT",),
                "target_pose_kps": ("POSE_KEYPOINT",),
                "image": ("IMAGE",),
            }
        }

    RETURN_TYPES = ("IMAGE",)
    FUNCTION = "offset_image"
    CATEGORY = "ControlNet Preprocessors/Pose Keypoint Postprocess"

    def offset_image(self, source_pose_kps, target_pose_kps, image):
        """Process a batch of (source keypoints, target keypoints, image) triples.

        Parameters
        ----------
        source_pose_kps : list[dict]
            Batch of source POSE_KEYPOINT dicts (OpenPose format).
        target_pose_kps : list[dict]
            Batch of target POSE_KEYPOINT dicts, same length as *source_pose_kps*.
        image : torch.Tensor
            Batch of images with shape [B, H, W, C] in float32 on [0, 1].

        Returns
        -------
        tuple[torch.Tensor]
            Transformed images as a single [B, H, W, C] float32 tensor on [0, 1].
        """
        # image tensor: [B, H, W, C] float32 in [0, 1]
        batch_size = image.shape[0]
        n_src = len(source_pose_kps)
        n_tgt = len(target_pose_kps)

        if n_src != batch_size or n_tgt != batch_size:
            log.warning(
                "OffsetImageByFaceDifference: batch size mismatch – "
                "image batch=%d, source_pose_kps=%d, target_pose_kps=%d. "
                "Indices will be clamped to the available range.",
                batch_size, n_src, n_tgt,
            )

        out_frames = []
        for i in range(batch_size):
            img_tensor = image[i]  # (H, W, C) float32
            img_np = img_tensor.cpu().numpy()  # (H, W, C) float32 in [0, 1]
            h, w = img_np.shape[:2]

            # Select the corresponding keypoint dict (clamp to available length)
            src_frame = source_pose_kps[min(i, n_src - 1)]
            tgt_frame = target_pose_kps[min(i, n_tgt - 1)]

            # Get normalised [0, 1] coordinates from each frame independently.
            # Normalising by each frame's own canvas dimensions ensures that
            # a source detected at 384×512 and a target detected at 512×512
            # are compared in the same coordinate space.
            src_norm, src_valid = _get_face_keypoints_normalised(src_frame)
            tgt_norm, tgt_valid = _get_face_keypoints_normalised(tgt_frame)

            transformed = img_np  # default: pass through unchanged

            if src_norm is not None and tgt_norm is not None:
                if src_norm.shape == tgt_norm.shape:
                    # Scale normalised coords to the actual image's pixel space
                    # so the affine is estimated and applied consistently.
                    scale = np.array([w, h], dtype=np.float32)
                    src_px = src_norm * scale
                    tgt_px = tgt_norm * scale

                    both_valid = src_valid & tgt_valid
                    M = _compute_affine_transform(src_px, tgt_px, both_valid)
                    if M is not None:
                        transformed = _apply_affine(img_np, M, h, w)

            out_tensor = torch.from_numpy(transformed)
            out_frames.append(out_tensor)

        return (torch.stack(out_frames, dim=0),)


NODE_CLASS_MAPPINGS = {
    "OffsetImageByFaceDifference": OffsetImageByFaceDifference,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "OffsetImageByFaceDifference": "Offset Image by Face Difference",
}
