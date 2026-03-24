#!/usr/bin/env python3

import os
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np
import rospy
import sensor_msgs.point_cloud2 as pc2
import tf2_ros
from cv_bridge import CvBridge, CvBridgeError
from message_filters import ApproximateTimeSynchronizer, Subscriber
from sensor_msgs.msg import CameraInfo, Image, PointCloud2

try:
    from tf2_sensor_msgs.tf2_sensor_msgs import do_transform_cloud
except ImportError:
    do_transform_cloud = None


class LidarDepthCloudComparator:
    def __init__(self) -> None:
        self.bridge = CvBridge()
        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(30.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        self.lidar_topic = rospy.get_param("~lidar_topic", "/points_for_gs")
        self.depth_topic = rospy.get_param("~depth_topic", "/depth_for_gs")
        self.camera_info_topic = rospy.get_param("~camera_info_topic", "/camera_info")
        self.output_lidar_topic = rospy.get_param("~output_lidar_topic", "~lidar_cloud_aligned")
        self.output_depth_topic = rospy.get_param("~output_depth_topic", "~depth_cloud_aligned")
        self.target_frame = rospy.get_param("~target_frame", "")

        self.queue_size = int(rospy.get_param("~queue_size", 20))
        self.sync_slop = float(rospy.get_param("~sync_slop", 0.03))
        self.min_depth_m = float(rospy.get_param("~min_depth_m", 0.05))
        self.max_depth_m = float(rospy.get_param("~max_depth_m", 80.0))
        self.depth_scale = float(rospy.get_param("~depth_scale", 0.001))
        self.sample_step = max(1, int(rospy.get_param("~sample_step", 1)))
        self.publish_every_n = max(1, int(rospy.get_param("~publish_every_n", 1)))
        self.transform_timeout = float(rospy.get_param("~transform_timeout", 0.1))

        self.save_dir = rospy.get_param("~save_dir", "")
        self.save_frame_indices = self._parse_frame_indices(rospy.get_param("~save_frame_indices", [0, 1]))

        self.pair_count = 0
        self.saved_count = 0

        self.pub_lidar = rospy.Publisher(self.output_lidar_topic, PointCloud2, queue_size=1)
        self.pub_depth = rospy.Publisher(self.output_depth_topic, PointCloud2, queue_size=1)

        sub_lidar = Subscriber(self.lidar_topic, PointCloud2)
        sub_depth = Subscriber(self.depth_topic, Image)
        sub_info = Subscriber(self.camera_info_topic, CameraInfo)

        self.sync = ApproximateTimeSynchronizer(
            [sub_lidar, sub_depth, sub_info],
            queue_size=self.queue_size,
            slop=self.sync_slop,
            allow_headerless=False,
        )
        self.sync.registerCallback(self.synced_callback)

        rospy.loginfo("compare_lidar_depth_clouds started")
        rospy.loginfo("  lidar_topic=%s", self.lidar_topic)
        rospy.loginfo("  depth_topic=%s", self.depth_topic)
        rospy.loginfo("  camera_info_topic=%s", self.camera_info_topic)
        rospy.loginfo("  output_lidar_topic=%s", self.output_lidar_topic)
        rospy.loginfo("  output_depth_topic=%s", self.output_depth_topic)
        if self.target_frame:
            rospy.loginfo("  target_frame=%s", self.target_frame)
        if self.save_dir:
            rospy.loginfo("  save_dir=%s", self.save_dir)
            rospy.loginfo("  save_frame_indices=%s", self.save_frame_indices)

    @staticmethod
    def _parse_frame_indices(raw_indices: Sequence[int]) -> List[int]:
        if isinstance(raw_indices, int):
            return [raw_indices]
        cleaned: List[int] = []
        for idx in raw_indices:
            try:
                value = int(idx)
            except (TypeError, ValueError):
                continue
            if value >= 0:
                cleaned.append(value)
        return sorted(set(cleaned))

    def synced_callback(self, lidar_msg: PointCloud2, depth_msg: Image, info_msg: CameraInfo) -> None:
        depth_cloud_msg = self.depth_to_cloud(depth_msg, info_msg)
        if depth_cloud_msg is None:
            return

        target_frame = self.target_frame if self.target_frame else lidar_msg.header.frame_id

        aligned_lidar = self.transform_cloud(lidar_msg, target_frame)
        aligned_depth = self.transform_cloud(depth_cloud_msg, target_frame)
        if aligned_lidar is None or aligned_depth is None:
            return

        if self.pair_count % self.publish_every_n == 0:
            self.pub_lidar.publish(aligned_lidar)
            self.pub_depth.publish(aligned_depth)

        if self.save_dir and self.pair_count in self.save_frame_indices:
            self.save_pair(self.pair_count, aligned_lidar, aligned_depth)

        self.pair_count += 1

    def transform_cloud(self, cloud_msg: PointCloud2, target_frame: str) -> Optional[PointCloud2]:
        if cloud_msg.header.frame_id == target_frame:
            return cloud_msg

        if do_transform_cloud is None:
            rospy.logwarn_throttle(5.0, "tf2_sensor_msgs not available; cannot transform PointCloud2")
            return None

        try:
            transform = self.tf_buffer.lookup_transform(
                target_frame,
                cloud_msg.header.frame_id,
                cloud_msg.header.stamp,
                rospy.Duration(self.transform_timeout),
            )
            cloud_out = do_transform_cloud(cloud_msg, transform)
            cloud_out.header.stamp = cloud_msg.header.stamp
            return cloud_out
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException, tf2_ros.ExtrapolationException) as exc:
            rospy.logwarn_throttle(2.0, "TF transform failed: %s", str(exc))
            return None

    def depth_to_cloud(self, depth_msg: Image, info_msg: CameraInfo) -> Optional[PointCloud2]:
        try:
            if depth_msg.encoding in ("16UC1", "mono16"):
                depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough").astype(np.float32)
                depth *= self.depth_scale
            elif depth_msg.encoding in ("32FC1", "32FC1; compressedDepth"):
                depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough").astype(np.float32)
            else:
                rospy.logwarn_throttle(5.0, "Unsupported depth encoding: %s", depth_msg.encoding)
                return None
        except CvBridgeError as exc:
            rospy.logwarn_throttle(2.0, "CvBridge conversion failed: %s", str(exc))
            return None

        fx = info_msg.K[0]
        fy = info_msg.K[4]
        cx = info_msg.K[2]
        cy = info_msg.K[5]
        if fx <= 0.0 or fy <= 0.0:
            rospy.logwarn_throttle(5.0, "Invalid camera intrinsics in CameraInfo")
            return None

        rows, cols = depth.shape
        vv, uu = np.indices((rows, cols), dtype=np.float32)

        if self.sample_step > 1:
            vv = vv[:: self.sample_step, :: self.sample_step]
            uu = uu[:: self.sample_step, :: self.sample_step]
            depth = depth[:: self.sample_step, :: self.sample_step]

        valid = np.isfinite(depth)
        valid &= depth > self.min_depth_m
        valid &= depth < self.max_depth_m
        if not np.any(valid):
            rospy.logwarn_throttle(2.0, "No valid depth points in frame")
            return None

        z = depth[valid]
        u = uu[valid]
        v = vv[valid]

        x = (u - cx) * z / fx
        y = (v - cy) * z / fy

        points = np.column_stack((x, y, z)).astype(np.float32)
        header = depth_msg.header
        return pc2.create_cloud_xyz32(header, points.tolist())

    def save_pair(self, frame_index: int, lidar_msg: PointCloud2, depth_msg: PointCloud2) -> None:
        os.makedirs(self.save_dir, exist_ok=True)

        stamp_ns = lidar_msg.header.stamp.to_nsec()
        lidar_points = self.pointcloud2_to_xyz(lidar_msg)
        depth_points = self.pointcloud2_to_xyz(depth_msg)

        lidar_path = os.path.join(self.save_dir, f"frame_{frame_index:06d}_{stamp_ns}_lidar.pcd")
        depth_path = os.path.join(self.save_dir, f"frame_{frame_index:06d}_{stamp_ns}_depth.pcd")

        self.write_ascii_pcd(lidar_path, lidar_points)
        self.write_ascii_pcd(depth_path, depth_points)

        self.saved_count += 1
        rospy.loginfo("Saved frame pair %d: %s | %s", frame_index, lidar_path, depth_path)

    @staticmethod
    def pointcloud2_to_xyz(cloud_msg: PointCloud2) -> np.ndarray:
        points = []
        for p in pc2.read_points(cloud_msg, field_names=("x", "y", "z"), skip_nans=True):
            points.append([float(p[0]), float(p[1]), float(p[2])])
        if not points:
            return np.empty((0, 3), dtype=np.float32)
        return np.asarray(points, dtype=np.float32)

    @staticmethod
    def write_ascii_pcd(file_path: str, points_xyz: np.ndarray) -> None:
        n = int(points_xyz.shape[0])
        with open(file_path, "w", encoding="utf-8") as f:
            f.write("# .PCD v0.7 - Point Cloud Data file format\n")
            f.write("VERSION 0.7\n")
            f.write("FIELDS x y z\n")
            f.write("SIZE 4 4 4\n")
            f.write("TYPE F F F\n")
            f.write("COUNT 1 1 1\n")
            f.write(f"WIDTH {n}\n")
            f.write("HEIGHT 1\n")
            f.write("VIEWPOINT 0 0 0 1 0 0 0\n")
            f.write(f"POINTS {n}\n")
            f.write("DATA ascii\n")
            for x, y, z in points_xyz:
                f.write(f"{x:.6f} {y:.6f} {z:.6f}\n")


def main() -> None:
    rospy.init_node("compare_lidar_depth_clouds", anonymous=False)
    _ = LidarDepthCloudComparator()
    rospy.spin()


if __name__ == "__main__":
    main()
