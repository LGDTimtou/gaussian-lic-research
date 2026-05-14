/*
 * Gaussian-LIC: Real-Time Photo-Realistic SLAM with Gaussian Splatting and LiDAR-Inertial-Camera Fusion
 * Copyright (C) 2025 Xiaolei Lang
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#pragma once

#include "yaml_utils.h"

#include <chrono>
#include <deque>
#include <queue>
#include <iostream>
#include <memory>
#include <mutex>
#include <thread>

#include <geometry_msgs/PoseStamped.h>
#include <ros/ros.h>
#include <ros/package.h>
#include <sensor_msgs/Image.h>
#include <sensor_msgs/PointCloud2.h>
#include <tf/tf.h>
#include <tf/transform_broadcaster.h>
#include <tf_conversions/tf_eigen.h>

#include <cv_bridge/cv_bridge.h>
#include <image_transport/image_transport.h>

#include <pcl/io/pcd_io.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl_conversions/pcl_conversions.h>

#include <eigen_conversions/eigen_msg.h>
#include <Eigen/Eigen>

#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>

class Params
{
public:
    Params(const YAML::Node &node)
    {
        std::string pkg_path = ros::package::getPath("gaussian_lic");
        result_root = pkg_path + "/result";

        height = node["height"].as<int>();
        width = node["width"].as<int>();
        fx = node["fx"].as<double>();
        fy = node["fy"].as<double>();
        cx = node["cx"].as<double>();
        cy = node["cy"].as<double>();

        if (node["result_root"]) result_root = node["result_root"].as<std::string>();

        select_every_k_frame = node["select_every_k_frame"].as<int>();
        max_keyframes_handled = node["max_keyframes_handled"] ? node["max_keyframes_handled"].as<int>() : -1;
        depth_completion = node["depth_completion"].as<bool>();
        patch_size = node["patch_size"].as<int>();
        max_depth = node["max_depth"].as<double>();
        rgb_edge_canny_low = node["rgb_edge_canny_low"] ? node["rgb_edge_canny_low"].as<double>() : 80.0;
        rgb_edge_canny_high = node["rgb_edge_canny_high"] ? node["rgb_edge_canny_high"].as<double>() : 180.0;
        depth_edge_canny_low = node["depth_edge_canny_low"] ? node["depth_edge_canny_low"].as<double>() : 30.0;
        depth_edge_canny_high = node["depth_edge_canny_high"] ? node["depth_edge_canny_high"].as<double>() : 100.0;
        rgb_only_edge_map = node["rgb_only_edge_map"] ? node["rgb_only_edge_map"].as<bool>() : false;
            disable_file_writes = node["disable_file_writes"] ? node["disable_file_writes"].as<bool>() : false;
        dataset_name = node["dataset_name"] ? node["dataset_name"].as<std::string>() : "";
        dataset_bag_path = node["dataset_bag_path"] ? node["dataset_bag_path"].as<std::string>() : "";
        tree_max_leaves = node["tree_max_leaves"] ? node["tree_max_leaves"].as<int>() : 0;
        tree_type = node["tree_type"] ? node["tree_type"].as<std::string>() : "quadtree";
        tree_max_aspect_ratio = node["tree_max_aspect_ratio"] ? node["tree_max_aspect_ratio"].as<double>() : 1.5;
        coverage_alpha_threshold = node["coverage_alpha_threshold"] ? node["coverage_alpha_threshold"].as<double>() : 0.1;
        coverage_rect_threshold = node["coverage_rect_threshold"] ? node["coverage_rect_threshold"].as<double>() : 1.0;
        tree_min_leaf_size = node["tree_min_leaf_size"] ? node["tree_min_leaf_size"].as<int>() : 4;
        initial_opacity = node["initial_opacity"] ? node["initial_opacity"].as<double>() : 0.1;
        splat_scale_multiplier = node["splat_scale_multiplier"] ? node["splat_scale_multiplier"].as<double>() : 0.9;
        orient_gaussians_with_normals =
            node["orient_gaussians_with_normals"] ? node["orient_gaussians_with_normals"].as<bool>() : false;
        if (height == 512 && width == 640) engine_path = pkg_path + "/ckpt/spnet_512_640.engine";
        if (height == 480 && width == 640) engine_path = pkg_path + "/ckpt/spnet_480_640.engine";

        sh_degree = node["sh_degree"].as<int>();
        white_background = node["white_background"].as<bool>();
        random_background = node["random_background"].as<bool>();
        convert_SHs_python = node["convert_SHs_python"].as<bool>();
        compute_cov3D_python = node["compute_cov3D_python"].as<bool>();
        lambda_erank = node["lambda_erank"].as<double>();

        position_lr = node["position_lr"].as<double>();
        feature_lr = node["feature_lr"].as<double>();
        opacity_lr = node["opacity_lr"].as<double>();
        scaling_lr = node["scaling_lr"].as<double>();
        rotation_lr = node["rotation_lr"].as<double>();
        lambda_dssim = node["lambda_dssim"].as<double>();
        optimize_depth = node["optimize_depth"].as<bool>();
        lambda_depth = node["lambda_depth"].as<double>();
        iteration_decay = node["iteration_decay"].as<bool>();
        enable_optimization = node["enable_optimization"] ? node["enable_optimization"].as<bool>() : true;
        optimization_max_iters = node["optimization_max_iters"] ? node["optimization_max_iters"].as<int>() : 100;
        enable_optimization_snapshots =
            node["enable_optimization_snapshots"] ? node["enable_optimization_snapshots"].as<bool>() : true;
        save_snapshot_images =
            node["save_snapshot_images"] ? node["save_snapshot_images"].as<bool>() : true;

        process_only_selected_frame = node["process_only_selected_frame"] ? node["process_only_selected_frame"].as<bool>() : false;
        selected_frame_number = node["selected_frame_number"] ? node["selected_frame_number"].as<int>() : -1;

        apply_exposure = node["apply_exposure"].as<bool>();
        exposure_lr = node["exposure_lr"].as<double>();
        skybox_points_num = node["skybox_points_num"].as<int>();
        skybox_radius = node["skybox_radius"].as<int>();
    }

    /// dataset
    int height;
    int width;
    double fx;
    double fy;
    double cx;
    double cy;

    std::string result_root;

    int select_every_k_frame;
    int max_keyframes_handled;
    bool depth_completion;
    int patch_size;
    double max_depth;
    double rgb_edge_canny_low;
    double rgb_edge_canny_high;
    double depth_edge_canny_low;
    double depth_edge_canny_high;
    bool rgb_only_edge_map;
    std::string dataset_name;
    std::string dataset_bag_path;
    bool disable_file_writes;
    int tree_max_leaves;
    std::string tree_type;
    double tree_max_aspect_ratio;
    double coverage_alpha_threshold;
    double coverage_rect_threshold;
    int tree_min_leaf_size;
    double initial_opacity;
    double splat_scale_multiplier;
    bool orient_gaussians_with_normals;
    std::string engine_path;

    /// gaussian
    int sh_degree;
    bool white_background;
    bool random_background;
    bool convert_SHs_python;
    bool compute_cov3D_python;
    float lambda_erank;

    double position_lr;
    double feature_lr;
    double opacity_lr;
    double scaling_lr;
    double rotation_lr;
    double lambda_dssim;
    bool optimize_depth;
    double lambda_depth;
    bool iteration_decay;
    bool enable_optimization;
    int optimization_max_iters;
    bool enable_optimization_snapshots;
    bool save_snapshot_images;

    bool apply_exposure;
    double exposure_lr;
    int skybox_points_num;
    int skybox_radius;
    bool process_only_selected_frame;
    int selected_frame_number;
};

struct Frame 
{
    sensor_msgs::PointCloud2ConstPtr point_msg;
    geometry_msgs::PoseStampedConstPtr pose_msg;
    sensor_msgs::ImageConstPtr image_msg;
    sensor_msgs::ImageConstPtr depth_msg;
};