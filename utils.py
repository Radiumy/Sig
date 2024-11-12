import open3d as o3d
import base64
import io
import torch.nn.functional as F
import torch
import pytorch3d.ops as ops
from scipy.spatial.transform import Rotation as R
from collections import Counter
import faiss
from core_datatype import *


def encode_image_from_pil(image):
    """
    将 PIL 图像转换为 base64 编码的字符串。向LLM发图片的必经步骤。
    :param image: ImageFile
    :return: str
    """
    # 创建一个 BytesIO 对象来保存图像数据
    buffered = io.BytesIO()
    # 将图像保存到 BytesIO 对象中
    image.save(buffered, format="PNG")
    # 获取二进制图像数据并进行 base64 编码
    img_str = base64.b64encode(buffered.getvalue()).decode('utf-8')
    return img_str


def get_image_patch(image, bbox):
    """
    返回roi, 带有一些padding（和concept graph的trick一致）
    :param image:
    :param bbox:
    :return:
    """
    padding = 20  # Adjust the padding amount as needed

    image_crops = []
    preprocessed_images = []
    text_tokens = []

    x_min, y_min, x_max, y_max = bbox
    image_width, image_height = image.size
    left_padding = min(padding, x_min)
    top_padding = min(padding, y_min)
    right_padding = min(padding, image_width - x_max)
    bottom_padding = min(padding, image_height - y_max)

    x_min -= left_padding
    y_min -= top_padding
    x_max += right_padding
    y_max += bottom_padding

    return image.crop((x_min, y_min, x_max, y_max))


def expand_3d_box(bbox: torch.Tensor, eps=0.02) -> torch.Tensor:
    '''
    Expand the side of 3D boxes such that each side has at least eps length.
    Assumes the bbox cornder order in open3d convention.

    bbox: (N, 8, D)

    returns: (N, 8, D)
    '''
    center = bbox.mean(dim=1)  # shape: (N, D)

    va = bbox[:, 1, :] - bbox[:, 0, :]  # shape: (N, D)
    vb = bbox[:, 2, :] - bbox[:, 0, :]  # shape: (N, D)
    vc = bbox[:, 3, :] - bbox[:, 0, :]  # shape: (N, D)

    a = torch.linalg.vector_norm(va, ord=2, dim=1, keepdim=True)  # shape: (N, 1)
    b = torch.linalg.vector_norm(vb, ord=2, dim=1, keepdim=True)  # shape: (N, 1)
    c = torch.linalg.vector_norm(vc, ord=2, dim=1, keepdim=True)  # shape: (N, 1)

    va = torch.where(a < eps, va / a * eps, va)  # shape: (N, D)
    vb = torch.where(b < eps, vb / b * eps, vb)  # shape: (N, D)
    vc = torch.where(c < eps, vc / c * eps, vc)  # shape: (N, D)

    new_bbox = torch.stack([
        center - va / 2.0 - vb / 2.0 - vc / 2.0,
        center + va / 2.0 - vb / 2.0 - vc / 2.0,
        center - va / 2.0 + vb / 2.0 - vc / 2.0,
        center - va / 2.0 - vb / 2.0 + vc / 2.0,
        center + va / 2.0 + vb / 2.0 + vc / 2.0,
        center - va / 2.0 + vb / 2.0 + vc / 2.0,
        center + va / 2.0 - vb / 2.0 + vc / 2.0,
        center + va / 2.0 + vb / 2.0 - vc / 2.0,
    ], dim=1)  # shape: (N, 8, D)

    new_bbox = new_bbox.to(bbox.device)
    new_bbox = new_bbox.type(bbox.dtype)

    return new_bbox


class Processor3D:
    def __init__(self, cfg, device):
        self.background_classes = cfg.background_classes
        self.camera_k = np.array(cfg.camera_k)
        self.device = device
        self.cfg = cfg
        self.debug = cfg.debug

    def get_bounding_box(self, pcd):
        if len(pcd.points) >= 4:
            try:
                return pcd.get_oriented_bounding_box(robust=True)
            except RuntimeError as e:
                print(f"Met {e}, use axis aligned bounding box instead")
                return pcd.get_axis_aligned_bounding_box()
        else:
            return pcd.get_axis_aligned_bounding_box()

    def pcd_denoise_dbscan(self,pcd: o3d.geometry.PointCloud) -> o3d.geometry.PointCloud:
        # Remove noise via clustering
        pcd_clusters = pcd.cluster_dbscan(
            eps=self.cfg.dbscan_eps,
            min_points=self.cfg.dbscan_min_points,
        )

        # Convert to numpy arrays
        obj_points = np.asarray(pcd.points)
        obj_colors = np.asarray(pcd.colors)
        pcd_clusters = np.array(pcd_clusters)

        # Count all labels in the cluster
        counter = Counter(pcd_clusters)

        # Remove the noise label
        if counter and (-1 in counter):
            del counter[-1]

        if counter:
            # Find the label of the largest cluster
            most_common_label, _ = counter.most_common(1)[0]

            # Create mask for points in the largest cluster
            largest_mask = pcd_clusters == most_common_label

            # Apply mask
            largest_cluster_points = obj_points[largest_mask]
            largest_cluster_colors = obj_colors[largest_mask]

            # If the largest cluster is too small, return the original point cloud
            if len(largest_cluster_points) < 5:
                return pcd

            # Create a new PointCloud object
            largest_cluster_pcd = o3d.geometry.PointCloud()
            largest_cluster_pcd.points = o3d.utility.Vector3dVector(largest_cluster_points)
            largest_cluster_pcd.colors = o3d.utility.Vector3dVector(largest_cluster_colors)

            pcd = largest_cluster_pcd

        return pcd

    def process_pcd(self,pcd, run_dbscan=True):
        pcd = pcd.voxel_down_sample(voxel_size=self.cfg.downsample_voxel_size)

        if self.cfg.dbscan_remove_noise and run_dbscan:
            pass
            pcd = self.pcd_denoise_dbscan(pcd)
        return pcd

    def merge_pcd_and_bbox3d(self, pcd1, pcd2):
        # merge pcd and bbox
        pcd1 += pcd2
        pcd1 = self.process_pcd(pcd1, run_dbscan = False)


        # Update 'bbox'
        bbox = self.get_bounding_box(pcd1)
        bbox.color = [0, 1, 0]
        return pcd1, bbox





    def from_detection2d_to_3d(self, detection2d_list, rgb_image, depth_array:np.array, pose):
        """
        按照concept graphs的代码获取2d检测结果对应的3d结果,以及在此期间筛选过后的2d结果
        :param detection2d_list: List[Detection2d]
        :param rgb_image: PIL image
        :param depth_image: np数组，单位为米
        :param pose: (x,y,z,qx,qy,qz,qw)
        :return:
        """

        def xyzq2matrix(pose: tuple):

            # 提取平移和四元数部分
            x, y, z, qx, qy, qz, qw = pose

            # 创建平移矩阵
            translation = np.array([x, y, z])

            # 使用 scipy 将四元数转换为旋转矩阵
            rotation = R.from_quat([qx, qy, qz, qw]).as_matrix()

            # 生成 4x4 的变换矩阵
            transform_matrix = np.eye(4)
            transform_matrix[:3, :3] = rotation
            transform_matrix[:3, 3] = translation

            return transform_matrix

        # 对2d检测结果滤波
        rgb_array = np.array(rgb_image)

        detection2d_list = self.filter_dets(detection2d_list, rgb_array)

        xyxys = get_xyxys_stack(detection2d_list)
        masks = get_masks_stack(detection2d_list)

        masks = self.mask_subtract_contained(xyxys, masks)

        for i, det in enumerate(detection2d_list):
            det.mask = masks[i]

        # 获取pcd和3d bbox
        pose_M = xyzq2matrix(pose)
        detection3d_list, detection2d_list = self.detections_to_obj_pcd_and_bbox(detection2d_list, masks, depth_array, rgb_array, pose_M)

        # if self.debug:
        #     shows = []
        #     for det in detection3d_list:
        #         shows.append(det.pcd)
        #         shows.append(det.bbox3d)
        #     o3d.visualization.draw_geometries(shows)

        assert len(detection3d_list) == len(detection2d_list)
        return detection2d_list, detection3d_list

    def filter_dets(self, detection2d_list, image_array: np.ndarray):  # Explicitly passing mask_conf_threshold

        # Filter out the objects based on various criteria
        detection2d_to_keep = []
        for detection2d in detection2d_list:
            # 跳过太小的
            mask_area = detection2d.mask.sum()
            if mask_area < max(self.cfg.mask_area_threshold, 10):
                continue

            # 跳过背景类物体（天花板，墙）
            if detection2d.class_name in self.background_classes:
                continue

            # 跳过非背景，但是太大的物体
            x1, y1, x2, y2 = detection2d.bbox2d
            bbox_area = (x2 - x1) * (y2 - y1)
            image_area = image_array.shape[0] * image_array.shape[1]
            if self.cfg.max_bbox_area_ratio is not None and bbox_area > self.cfg.max_bbox_area_ratio * image_area:
                continue

            # 跳过置信度太低的物体
            if self.cfg.mask_conf_threshold is not None and detection2d.confidence is not None:
                if detection2d.confidence < self.cfg.mask_conf_threshold:
                    continue

            detection2d_to_keep.append(detection2d)

        return detection2d_to_keep

    def mask_subtract_contained(self, xyxy, mask, th1=0.8, th2=0.7):
        '''
        Compute the containing relationship between all pair of bounding boxes.
        For each mask, subtract the mask of bounding boxes that are contained by it.

        Args:
            xyxy: (N, 4), in (x1, y1, x2, y2) format
            mask: (N, H, W), binary mask
            th1: float, threshold for computing intersection over box1
            th2: float, threshold for computing intersection over box2

        Returns:
            mask_sub: (N, H, W), binary mask
        '''
        xyxy = np.array(xyxy)
        N = xyxy.shape[0] # number of boxes

        # Get areas of each xyxy
        areas = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1]) # (N,)

        # Compute intersection boxes
        lt = np.maximum(xyxy[:, None, :2], xyxy[None, :, :2])  # left-top points (N, N, 2)
        rb = np.minimum(xyxy[:, None, 2:], xyxy[None, :, 2:])  # right-bottom points (N, N, 2)

        inter = (rb - lt).clip(min=0)  # intersection sizes (dx, dy), if no overlap, clamp to zero (N, N, 2)

        # Compute areas of intersection boxes
        inter_areas = inter[:, :, 0] * inter[:, :, 1] # (N, N)

        inter_over_box1 = inter_areas / areas[:, None] # (N, N)
        # inter_over_box2 = inter_areas / areas[None, :] # (N, N)
        inter_over_box2 = inter_over_box1.T # (N, N)

        # if the intersection area is smaller than th2 of the area of box1,
        # and the intersection area is larger than th1 of the area of box2,
        # then box2 is considered contained by box1
        contained = (inter_over_box1 < th2) & (inter_over_box2 > th1) # (N, N)
        contained_idx = contained.nonzero() # (num_contained, 2)

        mask_sub = mask.copy() # (N, H, W)
        # mask_sub[contained_idx[0]] = mask_sub[contained_idx[0]] & (~mask_sub[contained_idx[1]])
        for i in range(len(contained_idx[0])):
            mask_sub[contained_idx[0][i]] = mask_sub[contained_idx[0][i]] & (~mask_sub[contained_idx[1][i]])

        return mask_sub

    def detections_to_obj_pcd_and_bbox(self, detection2d_list, masks, depth_array, rgb_array, pose):
        """
            This function processes a batch of objects to create colored point clouds, apply transformations, and compute bounding boxes.

            Args:
                masks (numpy.ndarray): Array containing binary masks for each object.
                depth_array (numpy.ndarray): Array containing depth values.
                rgb_array (numpy.ndarray, optional): RGB image. Defaults to None.
                pose (numpy.ndarray, optional): Transformation matrix. Defaults to None.
            Returns:
                list: List of dictionaries containing processed objects. Each dictionary contains a point cloud and a bounding box.
            """

        def batch_mask_depth_to_points_colors(
                depth_tensor: torch.Tensor,
                masks_tensor: torch.Tensor,
                cam_K: torch.Tensor,
                image_rgb_tensor: torch.Tensor = None,  # Parameter for RGB image tensor
                device: str = 'cuda'
        ) -> tuple:
            """
            Converts a batch of masked depth images to 3D points and corresponding colors.

            Args:
                depth_tensor (torch.Tensor): A tensor of shape (N, H, W) representing the depth images.
                masks_tensor (torch.Tensor): A tensor of shape (N, H, W) representing the masks for each depth image.
                cam_K (torch.Tensor): A tensor of shape (3, 3) representing the camera intrinsic matrix.
                image_rgb_tensor (torch.Tensor, optional): A tensor of shape (N, H, W, 3) representing the RGB images. Defaults to None.
                device (str, optional): The device to perform the computation on. Defaults to 'cuda'.

            Returns:
                tuple: A tuple containing the 3D points tensor of shape (N, H, W, 3) and the colors tensor of shape (N, H, W, 3).
            """
            N, H, W = masks_tensor.shape
            fx, fy, cx, cy = cam_K[0, 0], cam_K[1, 1], cam_K[0, 2], cam_K[1, 2]

            # Generate grid of pixel coordinates
            y, x = torch.meshgrid(torch.arange(0, H, device=device), torch.arange(0, W, device=device), indexing='ij')
            z = depth_tensor.repeat(N, 1, 1) * masks_tensor  # Apply masks to depth

            valid = (z > 0).float()  # Mask out zeros

            x = (x - cx) * z / fx
            y = (y - cy) * z / fy

            points = torch.stack((x, y, z), dim=-1) * valid.unsqueeze(-1)  # Shape: (N, H, W, 3)

            if image_rgb_tensor is not None:
                # Repeat RGB image for each mask and apply masks
                repeated_rgb = image_rgb_tensor.repeat(N, 1, 1, 1) * masks_tensor.unsqueeze(-1)
                colors = repeated_rgb * valid.unsqueeze(-1)  # Apply valid mask to filter out background
            else:
                print("No RGB image provided, assigning random colors to objects")
                # log it as well

                # Generate a random color for each mask
                random_colors = torch.randint(0, 256, (N, 3), device=device,
                                              dtype=torch.float32) / 255.0  # RGB colors in [0, 1]
                # Expand dims to match (N, H, W, 3) and apply to valid points
                colors = random_colors.unsqueeze(1).unsqueeze(1).expand(-1, H, W, -1) * valid.unsqueeze(-1)

            return points, colors

        def dynamic_downsample(points, colors=None, target=5000):
            """
            Simplified and configurable downsampling function that dynamically adjusts the
            downsampling rate based on the number of input points. If a target of -1 is provided,
            downsampling is bypassed, returning the original points and colors.

            Args:
                points (torch.Tensor): Tensor of shape (N, 3) for N points.
                target (int): Target number of points to aim for in the downsampled output,
                              or -1 to bypass downsampling.
                colors (torch.Tensor, optional): Corresponding colors tensor of shape (N, 3).
                                                 Defaults to None.

            Returns:
                Tuple[torch.Tensor, Optional[torch.Tensor]]: Downsampled points and optionally
                                                             downsampled colors, or the original
                                                             points and colors if target is -1.
            """
            # Check if downsampling is bypassed
            if target == -1:
                return points, colors

            num_points = points.size(0)

            # If the number of points is less than or equal to the target, return the original points and colors
            if num_points <= target:
                return points, colors

            # Calculate downsampling factor to aim for the target number of points
            downsample_factor = max(1, num_points // target)

            # Select points based on the calculated downsampling factor
            downsampled_points = points[::downsample_factor]

            # If colors are provided, downsample them with the same factor
            downsampled_colors = colors[::downsample_factor] if colors is not None else None

            return downsampled_points, downsampled_colors



        def init_pcd_denoise_dbscan(pcd: o3d.geometry.PointCloud, eps=0.02, min_points=10) -> o3d.geometry.PointCloud:
            ## Remove noise via clustering
            pcd_clusters = pcd.cluster_dbscan(  # inint
                eps=eps,
                min_points=min_points,
            )

            # Convert to numpy arrays
            obj_points = np.asarray(pcd.points)
            obj_colors = np.asarray(pcd.colors)
            pcd_clusters = np.array(pcd_clusters)

            # Count all labels in the cluster
            counter = Counter(pcd_clusters)

            # Remove the noise label
            if counter and (-1 in counter):
                del counter[-1]

            if counter:
                # Find the label of the largest cluster
                most_common_label, _ = counter.most_common(1)[0]

                # Create mask for points in the largest cluster
                largest_mask = pcd_clusters == most_common_label

                # Apply mask
                largest_cluster_points = obj_points[largest_mask]
                largest_cluster_colors = obj_colors[largest_mask]

                # If the largest cluster is too small, return the original point cloud
                if len(largest_cluster_points) < 5:
                    return pcd

                # Create a new PointCloud object
                largest_cluster_pcd = o3d.geometry.PointCloud()
                largest_cluster_pcd.points = o3d.utility.Vector3dVector(largest_cluster_points)
                largest_cluster_pcd.colors = o3d.utility.Vector3dVector(largest_cluster_colors)

                pcd = largest_cluster_pcd

            return pcd

        def init_process_pcd(pcd, downsample_voxel_size, dbscan_remove_noise, dbscan_eps, dbscan_min_points,
                             run_dbscan=True):
            pcd = pcd.voxel_down_sample(voxel_size=downsample_voxel_size)

            if dbscan_remove_noise and run_dbscan:
                pcd = init_pcd_denoise_dbscan(
                    pcd,
                    eps=dbscan_eps,
                    min_points=dbscan_min_points
                )

            return pcd

        N, H, W = masks.shape
        device = self.device
        # Convert inputs to tensors and move to the specified device
        depth_tensor = torch.from_numpy(depth_array).to(device).float()
        masks_tensor = torch.from_numpy(masks).to(device).float()
        cam_K_tensor = torch.from_numpy(self.camera_k).to(device).float()

        if rgb_array is not None:
            image_rgb_tensor = torch.from_numpy(rgb_array).to(device).float() / 255.0  # Normalize RGB values
        else:
            image_rgb_tensor = None

        points_tensor, colors_tensor = batch_mask_depth_to_points_colors(
            depth_tensor, masks_tensor, cam_K_tensor, image_rgb_tensor, device
        )

        detection3d_list = []  # Initialize with placeholders
        detection2d_list_filtered = []
        for i in range(N):
            mask_points = points_tensor[i]
            mask_colors = colors_tensor[i] if colors_tensor is not None else None

            valid_points_mask = mask_points[:, :, 2] > 0
            if torch.sum(valid_points_mask) < self.cfg.min_points_threshold:
                continue

            valid_points = mask_points[valid_points_mask]
            valid_colors = mask_colors[valid_points_mask] if mask_colors is not None else None

            downsampled_points, downsampled_colors = dynamic_downsample(valid_points, colors=valid_colors,
                                                                        target=self.cfg.obj_pcd_max_points)

            # Create point cloud
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(downsampled_points.cpu().numpy())
            if downsampled_colors is not None:
                pcd.colors = o3d.utility.Vector3dVector(downsampled_colors.cpu().numpy())

            if pose is not None:
                pcd.transform(pose)  # Apply transformation directly to the point cloud
                pass

            pcd = init_process_pcd(
                pcd=pcd,
                downsample_voxel_size=self.cfg.downsample_voxel_size,
                dbscan_remove_noise=self.cfg.dbscan_remove_noise,
                dbscan_eps=self.cfg.dbscan_eps,
                dbscan_min_points=self.cfg.dbscan_min_points,
            )

            bbox = self.get_bounding_box(pcd)
            if bbox.volume() < 1e-6:
                continue

            detection3d_list.append(Detection3D(bbox,
                                                pcd,
                                                detection2d_list[i].class_name,
                                                detection2d_list[i].clip_feat))

            detection2d_list_filtered.append(detection2d_list[i])

        return detection3d_list, detection2d_list_filtered

    def compute_spatial_similarities(self, objects_map:list[Object], detection3d_list:list[Detection3D], downsample_voxel_size, device="cuda") -> torch.Tensor:
        def compute_3d_iou_accurate_batch(bbox1, bbox2):
            '''
            Compute IoU between two sets of oriented (or axis-aligned) 3D bounding boxes.

            bbox1: (M, 8, D), e.g. (M, 8, 3)
            bbox2: (N, 8, D), e.g. (N, 8, 3)

            returns: (M, N)
            '''
            # Must expend the box beforehand, otherwise it may results overestimated results
            bbox1 = expand_3d_box(bbox1, 0.02)
            bbox2 = expand_3d_box(bbox2, 0.02)

            bbox1 = bbox1[:, [0, 2, 5, 3, 1, 7, 4, 6]]
            bbox2 = bbox2[:, [0, 2, 5, 3, 1, 7, 4, 6]]

            inter_vol, iou = ops.box3d_overlap(bbox1.float(), bbox2.float())

            return iou

        # if downsample_voxel_size is None, raise an error
        if downsample_voxel_size is None:
            raise ValueError("downsample_voxel_size is not provided")

        # hardcoding for now because its this value is actually not supposed to be the downsample voxel size
        downsample_voxel_size = 0.025

        len_a = len(objects_map)
        len_b = len(detection3d_list)
        overlap_matrix = np.zeros((len_a, len_b))

        # Convert the point clouds into numpy arrays and then into FAISS indices for efficient search
        points_a = [np.asarray(obj.pcd.points, dtype=np.float32) for obj in objects_map]  # m arrays
        indices_a = [faiss.IndexFlatL2(points_a_arr.shape[1]) for points_a_arr in points_a]  # m indices

        # Add the points from the numpy arrays to the corresponding FAISS indices
        for idx_a, points_a_arr in zip(indices_a, points_a):
            idx_a.add(points_a_arr)

        points_b = [np.asarray(obj.pcd.points, dtype=np.float32) for obj in detection3d_list]  # n arrays

        bbox_a = get_bbox3ds_stacked_torch(objects_map)
        bbox_b = get_bbox3ds_stacked_torch(detection3d_list)

        # def compute_3d_iou_accurate_batch_safe(bbox1, bbox2):
        #     try:
        #         return compute_3d_iou_accurate_batch(bbox1, bbox2)
        #     except ValueError as e:
        #         if str(e) == "Plane vertices are not coplanar":
        #             # Log the error or handle it in a way that's appropriate for your application
        #             print("Non-coplanar boxes detected; returning zero IoU.")
        #             return torch.zeros((bbox1.size(0), bbox2.size(0)))  # Return a zero IoU matrix
        #         else:
        #             raise  # Re-raise other unexpected exceptions
        # ious = compute_3d_iou_accurate_batch_safe(bbox_a, bbox_b)

        ious = compute_3d_iou_accurate_batch(bbox_a, bbox_b)  # (m, n)

        # Compute the pairwise overlaps
        for idx_a in range(len_a):
            for idx_b in range(len_b):
                # skip if the boxes do not overlap at all
                if ious[idx_a, idx_b] < 1e-6:
                    continue

                # get the distance of the nearest neighbor of
                # each point in points_b[idx_b] to the points_a[idx_a]
                D, I = indices_a[idx_a].search(points_b[idx_b], 1)
                overlap = (D < downsample_voxel_size ** 2).sum()  # D is the squared distance

                # Calculate the ratio of points within the threshold
                overlap_matrix[idx_a, idx_b] = overlap / len(points_b[idx_b])



        spatial_sim = torch.from_numpy(overlap_matrix).T
        spatial_sim = spatial_sim.to(device)
        return spatial_sim

    def compute_visual_similarities(self, detection3d_list, objects_map):

        det_fts = get_clipfeats_stacked(detection3d_list)
        obj_fts = get_clipfeats_stacked(objects_map)


        det_fts = det_fts.unsqueeze(-1)  # (M, D, 1)
        obj_fts = obj_fts.T.unsqueeze(0)  # (1, D, N)

        visual_sim = F.cosine_similarity(det_fts, obj_fts, dim=1)  # (M, N)

        return visual_sim

    def aggregate_similarities(self, phys_bias: float, spatial_sim: torch.Tensor,
                               visual_sim: torch.Tensor) -> torch.Tensor:
        '''
        Aggregate spatial and visual similarities into a single similarity score

        Args:
            spatial_sim: a MxN tensor of spatial similarities
            visual_sim: a MxN tensor of visual similarities
        Returns:
            A MxN tensor of aggregated similarities
        '''

        sims = (1 + phys_bias) * spatial_sim + (1 - phys_bias) * visual_sim


        return sims

    def match_detections_to_objects(self, agg_sim: torch.Tensor, detection_threshold: float = float('-inf')):
        """
        Matches detections to objects based on similarity, returning match indices or None for unmatched.

        Args:
            agg_sim: Similarity matrix (detections vs. objects).
            detection_threshold: Threshold for a valid match (default: -inf).

        Returns:
            List of matching object indices (or None if unmatched) for each detection.
        """
        match_indices = []
        for detected_obj_idx in range(agg_sim.shape[0]):
            max_sim_value = agg_sim[detected_obj_idx].max()
            if max_sim_value <= detection_threshold:
                match_indices.append(None)
            else:
                match_indices.append(agg_sim[detected_obj_idx].argmax().item())

        return match_indices

    def associate(self, detection3d_list: list[Detection3D], objects_map):
        if len(objects_map) == 0:
            return

        # 假设detection3d_list 有N个，objects_map 有M个

        spatial_sim = self.compute_spatial_similarities(objects_map,detection3d_list,
                                                        self.cfg.downsample_voxel_size)  # (N, M)的numpy数组

        visual_sim = self.compute_visual_similarities(detection3d_list, objects_map)  # (N, M)的numpy数组


        # 0 TODO:这里通过相似度进行association的策略可以调整。比如分别为visual和spatial的相似度设定阈值，或者给spatial划分更大的权重来防止距离过远的物体被错误关联
        agg_sim = self.aggregate_similarities(
            phys_bias=self.cfg.phys_bias,
            spatial_sim=spatial_sim,
            visual_sim=visual_sim
        )

        # Perform matching of detections to existing objects
        match_indices = self.match_detections_to_objects(
            agg_sim=agg_sim,
            detection_threshold=self.cfg.sim_threshold  # Use the sim_threshold from the configuration
        )

        for match_idx,det3d in zip(match_indices,detection3d_list):
            if match_idx is not None:
                det3d.is_new = False
                det3d.associate_to = match_idx



""" Spatial relationship judger. """
import random

# Global variables
NUM_BASE_REL = 9


# Utils methods
def rotate_point(point: np.ndarray, theta: float):
    """rotate the point by theta along z-axis."""
    theta = -theta  # rotate counter-clockwise
    x, y = point
    # rotate
    xy = np.array([x, y])
    rotate_matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    xy = rotate_matrix @ xy
    # return
    return np.array([xy[0], xy[1]])


def rotate_pose(pose: np.ndarray, theta: float):
    """rotate the pose by theta along z-axis."""
    xc, yc, zc, xl, yf, zl, xr, yb, zu = pose
    # rotate
    xyf0 = np.array([xl, yf])
    xyf2 = np.array([xl, yb])
    xyb2 = np.array([xr, yb])
    xyb0 = np.array([xr, yf])
    xyc1 = np.array([xc, yc])
    # rotate
    xyf0 = rotate_point(xyf0, theta)
    xyf2 = rotate_point(xyf2, theta)
    xyb2 = rotate_point(xyb2, theta)
    xyb0 = rotate_point(xyb0, theta)
    xyc1 = rotate_point(xyc1, theta)
    # new pose
    xl = min(xyf0[0], xyf2[0], xyb2[0], xyb0[0])
    yf = min(xyf0[1], xyf2[1], xyb2[1], xyb0[1])
    zl = zl
    xc = xyc1[0]
    yc = xyc1[1]
    zc = zc
    xr = max(xyf0[0], xyf2[0], xyb2[0], xyb0[0])
    yb = max(xyf0[1], xyf2[1], xyb2[1], xyb0[1])
    zu = zu
    # return
    pose_new = np.array([xc, yc, zc, xl, yf, zl, xr, yb, zu])
    return pose_new


def iou_xy(pose_a: np.ndarray, pose_b: np.ndarray):
    """Compute the iou of two poses for xy plane"""
    xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = pose_a
    xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = pose_b
    # compute iou
    x1 = max(xl_a, xl_b)
    y1 = max(yf_a, yf_b)
    x2 = min(xr_a, xr_b)
    y2 = min(yb_a, yb_b)
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    inter = w * h
    area_a = (xr_a - xl_a) * (yb_a - yf_a)
    area_b = (xr_b - xl_b) * (yb_b - yf_b)
    iou_a = inter / area_a
    iou_b = inter / area_b
    return iou_a, iou_b


def iou_xyz(pose_a: np.ndarray, pose_b: np.ndarray):
    """Compute the iou of two poses for xyz space"""
    xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = pose_a
    xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = pose_b
    # compute iou
    x1 = max(xl_a, xl_b)
    y1 = max(yf_a, yf_b)
    z1 = max(zl_a, zl_b)
    x2 = min(xr_a, xr_b)
    y2 = min(yb_a, yb_b)
    z2 = min(zu_a, zu_b)
    w = max(0, x2 - x1)
    h = max(0, y2 - y1)
    d = max(0, z2 - z1)
    inter = w * h * d
    area_a = (xr_a - xl_a) * (yb_a - yf_a) * (zu_a - zl_a)
    area_b = (xr_b - xl_b) * (yb_b - yf_b) * (zu_b - zl_b)
    iou_a = inter / area_a
    iou_b = inter / area_b
    return iou_a, iou_b


# Constants
OVERLAP_THRESH = 0.8


class Points9:
    """Represent pose with 9 points."""

    # Interface methods
    @staticmethod
    def from_pcd(pcd: o3d.geometry.PointCloud | np.ndarray):
        """Parse the point cloud into 9 points."""
        if isinstance(pcd, o3d.geometry.PointCloud):
            points = np.asarray(pcd.points)
        else:
            points = pcd
        xc, yc, zc = np.mean(points, axis=0)
        xl, yf, zl = np.min(points, axis=0)
        xr, yb, zu = np.max(points, axis=0)
        return np.array([xc, yc, zc, xl, yf, zl, xr, yb, zu])

    @staticmethod
    def from_bbox(pos: np.ndarray, size: np.ndarray, center: np.ndarray | None = None):
        """Parse the bounding box into 9 points."""
        if center is None:
            center = pos
        xc, yc, zc = center
        xl, yf, zl = pos - size / 2
        xr, yb, zu = pos + size / 2
        return np.array([xc, yc, zc, xl, yf, zl, xr, yb, zu])

    @staticmethod
    def to_geometry(
        pos_p9: np.ndarray, color=None
    ) -> tuple[o3d.geometry.AxisAlignedBoundingBox, o3d.geometry.TriangleMesh]:
        """Parse the 9 points into bounding box & sphere."""
        if color is None:
            # random color
            color = np.random.rand(3)
            color = color * 0.5 + 0.5  # make it brighter
        xc, yc, zc, xl, yf, zl, xr, yb, zu = pos_p9
        # bounding box
        pos = np.array([xc, yc, zc])
        min_bound = np.array([xl, yf, zl])
        max_bound = np.array([xr, yb, zu])
        bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=min_bound, max_bound=max_bound)
        bbox.color = color
        # sphere
        radius = 0.05 * max(xr - xl, yb - yf, zu - zl)
        sphere = o3d.geometry.TriangleMesh.create_sphere(radius=radius)
        sphere.translate(pos)
        sphere.paint_uniform_color(color)
        # return
        return bbox, sphere

    @staticmethod
    def zeros():
        """Zero pose by 9 points, (xl, xc, xr, yf, yc, yb, zl, zc, zu)."""
        return np.zeros(9)

    @staticmethod
    def random_poses(num_sample: int):
        """Random pose by 9 points, (xl, xc, xr, yf, yc, yb, zl, zc, zu)."""
        points_c = np.random.rand(num_sample, 3)  # (xc, yc, zc)
        points_l = points_c - np.random.rand(num_sample, 3)  # (xl, yf, zl)
        points_r = points_c + np.random.rand(num_sample, 3)  # (xr, yb, zu)
        poses = np.concatenate((points_c, points_l, points_r), axis=1)
        return poses

    @staticmethod
    def random_pose_pair(num_sample: int, fliter_none: bool = True):
        """Random pose pair by 9 points, (xl, xc, xr, yf, yc, yb, zl, zc, zu)."""
        poses_a = Points9.random_poses(num_sample)
        poses_b = Points9.random_poses(num_sample)
        # filter pairs that has no relationship
        pair_valid = np.ones(num_sample, dtype=bool)
        if fliter_none:
            for i, (pose_a, pose_b) in enumerate(zip(poses_a, poses_b)):
                label = Points9.label(pose_a, pose_b)
                if label.sum() == 0:
                    pair_valid[i] = False
        poses_a = poses_a[pair_valid]
        poses_b = poses_b[pair_valid]
        return poses_a, poses_b

    @staticmethod
    def normalize_pair(pose_a: np.ndarray, pose_b: np.ndarray):
        """Normalize the pose of object A and B into a unit cube."""
        # normalize
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = pose_a
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = pose_b
        # normalize x
        x_max = max(xr_a, xr_b)
        x_min = min(xl_a, xl_b)
        scale = x_max - x_min
        offset = x_min
        xl_a = (xl_a - offset) / scale
        xc_a = (xc_a - offset) / scale
        xr_a = (xr_a - offset) / scale
        xl_b = (xl_b - offset) / scale
        xc_b = (xc_b - offset) / scale
        xr_b = (xr_b - offset) / scale
        # normalize y
        y_max = max(yb_a, yb_b)
        y_min = min(yf_a, yf_b)
        scale = y_max - y_min
        offset = y_min
        yf_a = (yf_a - offset) / scale
        yc_a = (yc_a - offset) / scale
        yb_a = (yb_a - offset) / scale
        yf_b = (yf_b - offset) / scale
        yc_b = (yc_b - offset) / scale
        yb_b = (yb_b - offset) / scale
        # normalize z
        z_max = max(zu_a, zu_b)
        z_min = min(zl_a, zl_b)
        scale = z_max - z_min
        offset = z_min
        zl_a = (zl_a - offset) / scale
        zc_a = (zc_a - offset) / scale
        zu_a = (zu_a - offset) / scale
        zl_b = (zl_b - offset) / scale
        zc_b = (zc_b - offset) / scale
        zu_b = (zu_b - offset) / scale
        # return
        return np.array(
            [
                xc_a,
                yc_a,
                zc_a,
                xl_a,
                yf_a,
                zl_a,
                xr_a,
                yb_a,
                zu_a,
                xc_b,
                yc_b,
                zc_b,
                xl_b,
                yf_b,
                zl_b,
                xr_b,
                yb_b,
                zu_b,
            ]
        )

    @staticmethod
    def normalize_pairs(pose_a: np.ndarray, pose_b: np.ndarray):
        """Normalize the poses of objects A and B into a unit cube."""

        assert (
            pose_a.shape[1] == 9 and pose_b.shape[1] == 9
        ), "Both input arrays should have a shape of (N, 9)"

        # Extract coordinates
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = np.split(pose_a, 9, axis=1)
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = np.split(pose_b, 9, axis=1)

        # Normalize x
        x_max = np.maximum(xr_a, xr_b)
        x_min = np.minimum(xl_a, xl_b)
        scale_x = x_max - x_min
        offset_x = x_min
        xl_a = (xl_a - offset_x) / scale_x
        xc_a = (xc_a - offset_x) / scale_x
        xr_a = (xr_a - offset_x) / scale_x
        xl_b = (xl_b - offset_x) / scale_x
        xc_b = (xc_b - offset_x) / scale_x
        xr_b = (xr_b - offset_x) / scale_x

        # Normalize y
        y_max = np.maximum(yb_a, yb_b)
        y_min = np.minimum(yf_a, yf_b)
        scale_y = y_max - y_min
        offset_y = y_min
        yf_a = (yf_a - offset_y) / scale_y
        yc_a = (yc_a - offset_y) / scale_y
        yb_a = (yb_a - offset_y) / scale_y
        yf_b = (yf_b - offset_y) / scale_y
        yc_b = (yc_b - offset_y) / scale_y
        yb_b = (yb_b - offset_y) / scale_y

        # Normalize z
        z_max = np.maximum(zu_a, zu_b)
        z_min = np.minimum(zl_a, zl_b)
        scale_z = z_max - z_min
        offset_z = z_min
        zl_a = (zl_a - offset_z) / scale_z
        zc_a = (zc_a - offset_z) / scale_z
        zu_a = (zu_a - offset_z) / scale_z
        zl_b = (zl_b - offset_z) / scale_z
        zc_b = (zc_b - offset_z) / scale_z
        zu_b = (zu_b - offset_z) / scale_z

        # Return
        return np.concatenate(
            [
                xc_a,
                yc_a,
                zc_a,
                xl_a,
                yf_a,
                zl_a,
                xr_a,
                yb_a,
                zu_a,
                xc_b,
                yc_b,
                zc_b,
                xl_b,
                yf_b,
                zl_b,
                xr_b,
                yb_b,
                zu_b,
            ],
            axis=1,
        )

    @staticmethod
    def normalize_pairs_zhouhao(pose_a: np.ndarray, pose_b: np.ndarray):
        """Normalize the poses of objects A and B into a unit cube."""

        assert (
                pose_a.shape[1] == 9 and pose_b.shape[1] == 9
        ), "Both input arrays should have a shape of (N, 9)"

        # Extract coordinates
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = np.split(pose_a, 9, axis=1)
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = np.split(pose_b, 9, axis=1)

        # Normalize x
        x_max = np.maximum(xr_a, xr_b)
        x_min = np.minimum(xl_a, xl_b)
        scale_x = x_max - x_min
        offset_x = x_min

        # Normalize y
        y_max = np.maximum(yb_a, yb_b)
        y_min = np.minimum(yf_a, yf_b)
        scale_y = y_max - y_min
        offset_y = y_min

        # Normalize z
        z_max = np.maximum(zu_a, zu_b)
        z_min = np.minimum(zl_a, zl_b)
        scale_z = z_max - z_min
        offset_z = z_min

        scale = np.maximum(scale_x, scale_y, scale_z)


        xl_a = (xl_a - offset_x) / scale
        xc_a = (xc_a - offset_x) / scale
        xr_a = (xr_a - offset_x) / scale
        xl_b = (xl_b - offset_x) / scale
        xc_b = (xc_b - offset_x) / scale
        xr_b = (xr_b - offset_x) / scale


        yf_a = (yf_a - offset_y) / scale
        yc_a = (yc_a - offset_y) / scale
        yb_a = (yb_a - offset_y) / scale
        yf_b = (yf_b - offset_y) / scale
        yc_b = (yc_b - offset_y) / scale
        yb_b = (yb_b - offset_y) / scale


        zl_a = (zl_a - offset_z) / scale
        zc_a = (zc_a - offset_z) / scale
        zu_a = (zu_a - offset_z) / scale
        zl_b = (zl_b - offset_z) / scale
        zc_b = (zc_b - offset_z) / scale
        zu_b = (zu_b - offset_z) / scale

        # Return
        return np.concatenate(
            [
                xc_a,
                yc_a,
                zc_a,
                xl_a,
                yf_a,
                zl_a,
                xr_a,
                yb_a,
                zu_a,
                xc_b,
                yc_b,
                zc_b,
                xl_b,
                yf_b,
                zl_b,
                xr_b,
                yb_b,
                zu_b,
            ],
            axis=1,
        )

    # Debug methods
    @staticmethod
    def visualize(poses: np.ndarray):
        """Visualize the random relation."""
        mesh_list = []
        # create origin axis
        origin = o3d.geometry.TriangleMesh.create_coordinate_frame(size=1.0)
        mesh_list.append(origin)

        # object A
        pose_a = poses[0:9]
        bbox, sphere = Points9.to_geometry(pose_a)
        sphere.paint_uniform_color(np.array([1, 0, 0]))
        bbox.color = np.array([1, 0, 0])  # red
        mesh_list.append(sphere)
        mesh_list.append(bbox)

        # object B
        pose_b = poses[9:18]
        bbox, sphere = Points9.to_geometry(pose_b)
        sphere.paint_uniform_color(np.array([0, 1, 0]))
        bbox.color = np.array([0, 1, 0])  # green
        mesh_list.append(sphere)
        mesh_list.append(bbox)

        # # create bbox of (-1, 1) by (-1, 1) by (-1, 1)
        # bbox = o3d.geometry.AxisAlignedBoundingBox(min_bound=[0, 0, 0], max_bound=[1, 1, 1])
        # # color
        # bbox.color = [0, 0, 1]
        # mesh_list.append(bbox)

        o3d.visualization.draw_geometries(mesh_list)

    # Basic directions
    @staticmethod
    def is_left(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0):
        """Judge whether object A is left of object B with view angle rotated by theta."""
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = rotate_pose(pose_a, theta)
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = rotate_pose(pose_b, theta)
        # compute x_13_b
        x_13_b = xl_b + (xr_b - xl_b) / 3.0
        # compute iou_left
        union_left = min(xr_a, x_13_b) - min(xl_a, x_13_b)
        if union_left > (xr_a - xl_a) / 2.0 and xr_a < (xr_b + xl_b) / 2.0:
            return True
        else:
            return False

    @staticmethod
    def is_right(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0):
        """Judge whether object A is right of object B with view angle rotated by theta."""
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = rotate_pose(pose_a, theta)
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = rotate_pose(pose_b, theta)
        # compute x_23_b
        x_23_b = xl_b + (xr_b - xl_b) * 2.0 / 3.0
        # compute iou_right
        union_right = max(xr_a, x_23_b) - max(xl_a, x_23_b)
        if union_right > (xr_a - xl_a) / 2.0 and xl_a > (xr_b + xl_b) / 2.0:
            return True
        else:
            return False

    @staticmethod
    def is_front(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0):
        """Judge whether object A is front of object B with view angle rotated by theta."""
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = rotate_pose(pose_a, theta)
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = rotate_pose(pose_b, theta)
        # compute y_13_b
        y_13_b = yf_b + (yb_b - yf_b) / 3.0
        # compute iou_front
        union_front = min(yb_a, y_13_b) - min(yf_a, y_13_b)
        if union_front > (yb_a - yf_a) / 2.0 and yb_a < (yb_b + yf_b) / 2.0:
            return True
        else:
            return False

    @staticmethod
    def is_behind(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0):
        """Judge whether object A is behind of object B with view angle rotated by theta."""
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = rotate_pose(pose_a, theta)
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = rotate_pose(pose_b, theta)
        # compute y_23_b
        y_23_b = yf_b + (yb_b - yf_b) * 2.0 / 3.0
        # compute iou_behind
        union_behind = max(yb_a, y_23_b) - max(yf_a, y_23_b)
        if union_behind > (yb_a - yf_a) / 2.0 and yf_a > (yb_b + yf_b) / 2.0:
            return True
        else:
            return False

    @staticmethod
    def is_on(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0):
        """Judge whether object A is on object B with view angle rotated by theta."""
        # on means z of A is larger than z of B, and iou between A and B is larger than OVERLAP_THRESH
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = pose_a
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = pose_b
        # compare iou_a first
        iou_a, iou_b = iou_xy(pose_a, pose_b)
        if iou_a < OVERLAP_THRESH:
            return False
        # compare z-axis, zl_a should be around or larger than zc_b
        zcl_b = (zc_b + zl_b) / 2.0  # middle of zc and zl
        if zl_a < zcl_b:
            return False
        # meanwhile, zl_a should not be too large
        if zl_a > (zu_b + (zu_a - zl_a)):
            return False
        return True

    @staticmethod
    def is_above(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0):
        """Judge whether object A is on object B with view angle rotated by theta."""
        # on means z of A is larger than z of B, and iou between A and B is larger than OVERLAP_THRESH
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = pose_a
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = pose_b
        # compare iou_a first
        iou_a, iou_b = iou_xy(pose_a, pose_b)
        if iou_a < OVERLAP_THRESH:
            return False
        # compare z-axis, zl_a should larger than zu_b
        if zl_a < zu_b:
            return False
        return True

    @staticmethod
    def is_in(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0):
        """Judge whether object A is in object B with view angle rotated by theta."""
        # on means z of A is larger than z of B, and iou between A and B is larger than OVERLAP_THRESH
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = pose_a
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = pose_b
        # compare iou_a first
        iou_a, iou_b = iou_xy(pose_a, pose_b)
        if iou_a < OVERLAP_THRESH:
            return False
        # compare z-axis, zl_b < zl_a < zu_a < zu_b
        if zl_b > zl_a or zl_a > zu_a or zu_a > zu_b:
            return False
        return True

    @staticmethod
    def is_under(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0):
        """Judge whether object A is on object B with view angle rotated by theta."""
        # on means z of A is larger than z of B, and iou between A and B is larger than OVERLAP_THRESH
        xc_a, yc_a, zc_a, xl_a, yf_a, zl_a, xr_a, yb_a, zu_a = pose_a
        xc_b, yc_b, zc_b, xl_b, yf_b, zl_b, xr_b, yb_b, zu_b = pose_b
        # compare iou_a first
        iou_a, iou_b = iou_xy(pose_a, pose_b)
        if iou_a < OVERLAP_THRESH:
            return False
        # compare z-axis, zl_a should larger than zu_b
        if zu_a > zl_b:
            return False
        return True

    @staticmethod
    def is_near(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0):
        """Judge whether object A is near object B with view angle rotated by theta."""
        dist_c = np.linalg.norm(pose_a[:3] - pose_b[:3])
        scale_a = pose_a[6:9] - pose_a[3:6]
        scale_b = pose_b[6:9] - pose_b[3:6]
        scale = np.linalg.norm(scale_a) + np.linalg.norm(scale_b)
        if dist_c < scale:
            return True
        else:
            return False

    @staticmethod
    def iou(pose_a: np.ndarray, pose_b: np.ndarray):
        """Compute iou between two objects."""
        iou_a, iou_b = iou_xyz(pose_a, pose_b)
        return iou_a, iou_b

    # Compose directions
    @staticmethod
    def label(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0) -> np.ndarray:
        """Label a vector encoding on relation."""
        relation_embeding = []
        relation_embeding.append(Points9.is_left(pose_a, pose_b, theta))
        relation_embeding.append(Points9.is_right(pose_a, pose_b, theta))
        relation_embeding.append(Points9.is_front(pose_a, pose_b, theta))
        relation_embeding.append(Points9.is_behind(pose_a, pose_b, theta))
        relation_embeding.append(Points9.is_on(pose_a, pose_b, theta))
        relation_embeding.append(Points9.is_above(pose_a, pose_b, theta))
        relation_embeding.append(Points9.is_in(pose_a, pose_b, theta))
        relation_embeding.append(Points9.is_under(pose_a, pose_b, theta))
        relation_embeding.append(Points9.is_near(pose_a, pose_b, theta))

        return np.array(relation_embeding).astype(np.int32)

    @staticmethod
    def describe(pose_a: np.ndarray, pose_b: np.ndarray, theta: float = 0.0) -> list[str]:
        """Label a vector encoding on relation."""
        relation_desc = []
        # if Points9.is_left(pose_a, pose_b, theta):
        #     relation_desc.append('left')
        # if Points9.is_right(pose_a, pose_b, theta):
        #     relation_desc.append('right')
        # if Points9.is_front(pose_a, pose_b, theta):
        #     relation_desc.append('front')
        # if Points9.is_behind(pose_a, pose_b, theta):
        #     relation_desc.append('behind')
        if Points9.is_above(pose_a, pose_b, theta):
            relation_desc.append('above')
        if Points9.is_in(pose_a, pose_b, theta):
            relation_desc.append('in')
        if Points9.is_under(pose_a, pose_b, theta):
            relation_desc.append('under')
        if Points9.is_near(pose_a, pose_b, theta):
            relation_desc.append('near')

        return relation_desc

    @staticmethod
    def positive_sample(label: np.ndarray):
        """Sample a positive sample from a label vector."""
        num_nonzero = np.count_nonzero(label)
        if num_nonzero == 0:
            return label  # no positive sample

        random_label = np.random.randint(0, 2, size=label.shape)
        positive_label = np.logical_and(label, random_label).astype(np.int32)
        if np.count_nonzero(positive_label) > 0:
            return positive_label
        else:
            return label

    @staticmethod
    def negative_sample(label: np.ndarray):
        """Sample a negative sample from a label vector."""
        random_label = np.random.randint(0, 2, size=label.shape)
        negative_label = np.logical_and(np.logical_not(label), random_label)
        negative_label = np.logical_or(
            negative_label, np.random.randint(0, 2, size=label.shape)
        ).astype(np.int32)
        return negative_label

    @staticmethod
    def translate(label: np.ndarray) -> str:
        """Translate label to string."""
        relation_str = []
        if label[0] > 0.5:
            relation_str.append("left")
        if label[1] > 0.5:
            relation_str.append("right")
        if label[2] > 0.5:
            relation_str.append("front")
        if label[3] > 0.5:
            relation_str.append("behind")
        if label[4] > 0.5:
            relation_str.append("on")
        if label[5] > 0.5:
            relation_str.append("above")
        if label[6] > 0.5:
            relation_str.append("in")
        if label[7] > 0.5:
            relation_str.append("under")
        if label[8] > 0.5:
            relation_str.append("near")
        if not relation_str:
            relation_str.append("none")
        return ",".join(relation_str)

    @staticmethod
    def vocabulary(label: np.ndarray) -> list[str]:
        """Translate label to string."""
        rel_sentence = []
        # possible relations
        if label[0] > 0.5:
            rel_sentence = []  # reset
            # left
            rel_sentence.append("A is left to B")
            if label[2] > 0.5:
                rel_sentence = []  # reset
                # front and left
                rel_sentence.append("A is at the front left of B")
                rel_sentence.append("A is in front left of B")
                rel_sentence.append("A is in left front of B")
                rel_sentence.append("A is left and front of B")
                if label[4] > 0.5:
                    rel_sentence = []  # reset
                    # on and left and front
                    rel_sentence.append("A is on left front side of B")
                    rel_sentence.append("A is on front left side of B")
                    rel_sentence.append("A is on left front corner of B")
                    rel_sentence.append("A is on front left corner of B")
                    rel_sentence.append("A is on and left and front of B")
                elif label[5] > 0.5:
                    rel_sentence = []
                    # above and left and front
                    rel_sentence.append("A is above left front side of B")
                    rel_sentence.append("A is above front left side of B")
                    rel_sentence.append("A is above left front corner of B")
                    rel_sentence.append("A is above front left corner of B")
                    rel_sentence.append("A is above and left and front of B")
                elif label[6] > 0.5:
                    rel_sentence = []
                    # in and left and front
                    rel_sentence.append("A is in left front side of B")
                    rel_sentence.append("A is in front left side of B")
                    rel_sentence.append("A is in left front corner of B")
                    rel_sentence.append("A is in front left corner of B")
                    rel_sentence.append("A is in and left and front of B")
                elif label[7] > 0.5:
                    rel_sentence = []
                    # under and left and front
                    rel_sentence.append("A is under left front side of B")
                    rel_sentence.append("A is under front left side of B")
                    rel_sentence.append("A is under left front corner of B")
                    rel_sentence.append("A is under front left corner of B")
                    rel_sentence.append("A is under and left and front of B")
            elif label[3] > 0.5:
                rel_sentence = []  # reset
                # behind and left
                rel_sentence.append("A is behind left of B")
                rel_sentence.append("A is left behind of B")
                rel_sentence.append("A is left and behind of B")
                rel_sentence.append("A is at the left back of B")
                if label[4] > 0.5:
                    rel_sentence = []  # reset
                    # on and left and behind
                    rel_sentence.append("A is on left back side of B")
                    rel_sentence.append("A is on back left side of B")
                    rel_sentence.append("A is on left back corner of B")
                    rel_sentence.append("A is on back left corner of B")
                    rel_sentence.append("A is on and left and back of B")
                elif label[5] > 0.5:
                    rel_sentence = []
                    # above and left and behind
                    rel_sentence.append("A is above left back side of B")
                    rel_sentence.append("A is above back left side of B")
                    rel_sentence.append("A is above left back corner of B")
                    rel_sentence.append("A is above back left corner of B")
                    rel_sentence.append("A is above and left and back of B")
                elif label[6] > 0.5:
                    rel_sentence = []
                    # in and left and behind
                    rel_sentence.append("A is in left back side of B")
                    rel_sentence.append("A is in back left side of B")
                    rel_sentence.append("A is in left back corner of B")
                    rel_sentence.append("A is in back left corner of B")
                    rel_sentence.append("A is in and left and back of B")
                elif label[7] > 0.5:
                    rel_sentence = []
                    # under and left and behind
                    rel_sentence.append("A is under left back side of B")
                    rel_sentence.append("A is under back left side of B")
                    rel_sentence.append("A is under left back corner of B")
                    rel_sentence.append("A is under back left corner of B")
                    rel_sentence.append("A is under and left and back of B")
            elif label[4] > 0.5:
                rel_sentence = []  # reset
                # on and left
                rel_sentence.append("A is on left side of B")
                rel_sentence.append("A is at left top of B")
                rel_sentence.append("A is on and left of B")
            elif label[5] > 0.5:
                rel_sentence = []  # reset
                # above and left
                rel_sentence.append("A is above left part of B")
                rel_sentence.append("A is above and left to B")
            elif label[6] > 0.5:
                rel_sentence = []  # reset
                # in and left
                rel_sentence.append("A is in left part of B")
                rel_sentence.append("A is in and left to B")
            elif label[7] > 0.5:
                rel_sentence = []  # reset
                # under and left
                rel_sentence.append("A is under left part of B")
                rel_sentence.append("A is under and left to B")
        elif label[1] > 0.5:
            rel_sentence = []  # reset
            # right
            rel_sentence.append("A is right to B")
            if label[2] > 0.5:
                rel_sentence = []  # reset
                # front and right
                rel_sentence.append("A is at the right front of B")
                rel_sentence.append("A is in front right of B")
                rel_sentence.append("A is in right front of B")
                rel_sentence.append("A is right and front of B")
                if label[4] > 0.5:
                    rel_sentence = []  # reset
                    # on and right and front
                    rel_sentence.append("A is on right front side of B")
                    rel_sentence.append("A is on front right side of B")
                    rel_sentence.append("A is on right front corner of B")
                    rel_sentence.append("A is on front right corner of B")
                    rel_sentence.append("A is on and right and front of B")
                elif label[5] > 0.5:
                    rel_sentence = []
                    # above and right and front
                    rel_sentence.append("A is above right front side of B")
                    rel_sentence.append("A is above front right side of B")
                    rel_sentence.append("A is above right front corner of B")
                    rel_sentence.append("A is above front right corner of B")
                    rel_sentence.append("A is above and right and front of B")
                elif label[6] > 0.5:
                    rel_sentence = []
                    # in and right and front
                    rel_sentence.append("A is in right front side of B")
                    rel_sentence.append("A is in front right side of B")
                    rel_sentence.append("A is in right front corner of B")
                    rel_sentence.append("A is in front right corner of B")
                    rel_sentence.append("A is in and right and front of B")
                elif label[7] > 0.5:
                    rel_sentence = []
                    # under and right and front
                    rel_sentence.append("A is under right front side of B")
                    rel_sentence.append("A is under front right side of B")
                    rel_sentence.append("A is under right front corner of B")
                    rel_sentence.append("A is under front right corner of B")
                    rel_sentence.append("A is under and right and front of B")
            elif label[3] > 0.5:
                rel_sentence = []  # reset
                # behind and right
                rel_sentence.append("A is at the right back of B")
                rel_sentence.append("A is behind right of B")
                rel_sentence.append("A is right behind of B")
                rel_sentence.append("A is right and behind of B")
                if label[4] > 0.5:
                    rel_sentence = []
                    # on and right and behind
                    rel_sentence.append("A is on right back side of B")
                    rel_sentence.append("A is on back right side of B")
                    rel_sentence.append("A is on right back corner of B")
                    rel_sentence.append("A is on back right corner of B")
                    rel_sentence.append("A is on and right and back of B")
                elif label[5] > 0.5:
                    rel_sentence = []
                    # above and right and behind
                    rel_sentence.append("A is above right back side of B")
                    rel_sentence.append("A is above back right side of B")
                    rel_sentence.append("A is above right back corner of B")
                    rel_sentence.append("A is above back right corner of B")
                    rel_sentence.append("A is above and right and back of B")
                elif label[6] > 0.5:
                    rel_sentence = []
                    # in and right and behind
                    rel_sentence.append("A is in right back side of B")
                    rel_sentence.append("A is in back right side of B")
                    rel_sentence.append("A is in right back corner of B")
                    rel_sentence.append("A is in back right corner of B")
                    rel_sentence.append("A is in and right and back of B")
                elif label[7] > 0.5:
                    rel_sentence = []
                    # under and right and behind
                    rel_sentence.append("A is under right back side of B")
                    rel_sentence.append("A is under back right side of B")
                    rel_sentence.append("A is under right back corner of B")
                    rel_sentence.append("A is under back right corner of B")
                    rel_sentence.append("A is under and right and back of B")
            elif label[4] > 0.5:
                rel_sentence = []  # reset
                # on and right
                rel_sentence.append("A is on right side of B")
                rel_sentence.append("A is at right top of B")
                rel_sentence.append("A is on and right of B")
            elif label[5] > 0.5:
                rel_sentence = []  # reset
                # above and right
                rel_sentence.append("A is above right part of B")
                rel_sentence.append("A is above and right to B")
            elif label[6] > 0.5:
                rel_sentence = []  # reset
                # in and right
                rel_sentence.append("A is in right part of B")
                rel_sentence.append("A is in and right to B")
            elif label[7] > 0.5:
                rel_sentence = []  # reset
                # under and right
                rel_sentence.append("A is under right part of B")
                rel_sentence.append("A is under and right to B")
        elif label[2] > 0.5:
            rel_sentence = []  # reset
            # front
            rel_sentence.append("A is in front of B")
            if label[4] > 0.5:
                rel_sentence = []  # reset
                # on and front
                rel_sentence.append("A is on front side of B")
                rel_sentence.append("A is at front top of B")
                rel_sentence.append("A is on and front of B")
            elif label[5] > 0.5:
                rel_sentence = []  # reset
                # above and front
                rel_sentence.append("A is above front part of B")
                rel_sentence.append("A is above and front to B")
            elif label[6] > 0.5:
                rel_sentence = []  # reset
                # in and front
                rel_sentence.append("A is in front part of B")
                rel_sentence.append("A is in and front to B")
            elif label[7] > 0.5:
                rel_sentence = []  # reset
                # under and front
                rel_sentence.append("A is under front part of B")
                rel_sentence.append("A is under and front to B")
        elif label[3] > 0.5:
            rel_sentence = []  # reset
            # behind
            rel_sentence.append("A is behind B")
            rel_sentence.append("A is in back of B")
            if label[4] > 0.5:
                rel_sentence = []  # reset
                # on and behind
                rel_sentence.append("A is on behind side of B")
                rel_sentence.append("A is at behind top of B")
                rel_sentence.append("A is on and behind of B")
            elif label[5] > 0.5:
                rel_sentence = []  # reset
                # above and behind
                rel_sentence.append("A is above behind part of B")
                rel_sentence.append("A is above and behind to B")
            elif label[6] > 0.5:
                rel_sentence = []  # reset
                # in and behind
                rel_sentence.append("A is in behind part of B")
                rel_sentence.append("A is in and behind to B")
            elif label[7] > 0.5:
                rel_sentence = []  # reset
                # under and behind
                rel_sentence.append("A is under behind part of B")
                rel_sentence.append("A is under and behind to B")
        elif label[4] > 0.5:
            rel_sentence = []  # reset
            # on
            rel_sentence.append("A is on B")
        elif label[5] > 0.5:
            rel_sentence = []  # reset
            # above
            rel_sentence.append("A is above B")
        elif label[6] > 0.5:
            rel_sentence = []  # reset
            # in
            rel_sentence.append("A is in B")
        elif label[7] > 0.5:
            rel_sentence = []  # reset
            # under
            rel_sentence.append("A is under B")
            rel_sentence.append("A is below B")
        # if is near, near doesn't conflict with other relations
        elif label[8] > 0.5:
            rel_sentence = []  # reset
            rel_sentence.append("A is near B")

        # filter out impossible relations
        if label[0] > 0.5 and label[1] > 0.5:
            rel_sentence = ["Impossible"]  # Can't be left and right
        if label[2] > 0.5 and label[3] > 0.5:
            rel_sentence = ["Impossible"]  # Can't be front and behind
        if label[4] > 0.5 and label[7] > 0.5:
            rel_sentence = ["Impossible"]  # Can't be  on and under
        if label[5] > 0.5 and label[6] > 0.5:
            rel_sentence = ["Impossible"]  # Can't be above and in
        if label[5] > 0.5 and label[7] > 0.5:
            rel_sentence = ["Impossible"]  # Can't be above and under
        if label[6] > 0.5 and label[7] > 0.5:
            rel_sentence = ["Impossible"]  # Can't be in and under

        if not rel_sentence:
            rel_sentence.append("A has no relationship with B")
        return rel_sentence

    @staticmethod
    def vocabulary_map():
        """Generate the vocabulary for all possible relation combination"""
        rel_map = {}
        for i in range(1 << NUM_BASE_REL):
            # transfer i to label
            binary_string = bin(i)[2:]
            label = [int(bit) for bit in binary_string]
            label = [0] * (NUM_BASE_REL - len(label)) + label
            rel_map[tuple(label)] = Points9.vocabulary(label)
        return rel_map


class SpatialRelSampler:
    """Sample spatial relation from a given pose"""

    def __init__(self, device):
        # build the basic rel vocabulary
        pose2rel_map = Points9.vocabulary_map()
        # check redundancy
        self.rel_list = []
        self.label_list = []
        for key, value in pose2rel_map.items():
            if value[0] not in self.rel_list:
                self.rel_list += value
            if value == ["Impossible"]:
                self.label_list.append((0, 0, 0, 0, 0, 0, 0, 0, 0))
            else:
                self.label_list.append(key)
        # remove duplicate
        self.rel_list = list(set(self.rel_list))
        # create P&N mask
        label_array = np.array(self.label_list)
        cross_or_sum = np.sum(
            np.logical_or(label_array[:, np.newaxis, :], label_array[np.newaxis, :, :]), axis=2
        )
        corss_and_sum = np.sum(
            np.logical_and(label_array[:, np.newaxis, :], label_array[np.newaxis, :, :]), axis=2
        )
        self_sum = np.sum(label_array, axis=1)
        mask = (cross_or_sum - self_sum) == 0
        mask[corss_and_sum == 0] = False
        mask[np.logical_and(corss_and_sum == 0, cross_or_sum == 0)] = True
        mask = mask.T.astype(np.float32)

        # combine rel
        self.full_rel_list = []
        for i in range(mask.shape[0]):
            full_rel_i = []
            for j in range(mask.shape[1]):
                if mask[i, j] == 1:
                    full_rel_i += pose2rel_map[self.label_list[j]]
            # remove duplicates
            full_rel_i = list(set(full_rel_i))
            self.full_rel_list.append(full_rel_i)

        # encode rel
        model, preprocess = clip.load("ViT-B/32", device=device)
        def encode(x): return model.encode_text(clip.tokenize(x).to(device)).detach().cpu().numpy()
        self.rel_embedding_map = {rel: encode(rel) for rel in self.rel_list}

    def sample_rel(self, label):
        """Sample a relation from a given pose"""
        label_idx = self.label_list.index(label)
        positive_rel = random.choice(self.full_rel_list[label_idx])
        #
        unrelevant_rel = [rel for rel in self.rel_list if rel not in self.full_rel_list[label_idx]]
        negative_rel = random.choice(unrelevant_rel)
        return positive_rel, negative_rel

    def sample_rel_embedding(self, label):
        """Sample a relation from a given pose"""
        label_idx = self.label_list.index(tuple(label))
        positive_rel = random.choice(self.full_rel_list[label_idx])
        #
        unrelevant_rel = [rel for rel in self.rel_list if rel not in self.full_rel_list[label_idx]]
        negative_rel = random.choice(unrelevant_rel)
        return self.rel_embedding_map[positive_rel], self.rel_embedding_map[negative_rel]
