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
        depth_completion = node["depth_completion"].as<bool>();
        patch_size = node["patch_size"].as<int>();
        max_depth = node["max_depth"].as<double>();
        if (height == 512 && width == 640) engine_path = pkg_path + "/ckpt/spnet_512_640.engine";
        if (height == 480 && width == 640) engine_path = pkg_path + "/ckpt/spnet_480_640.engine";

        sh_degree = node["sh_degree"].as<int>();
        white_background = node["white_background"].as<bool>();
        random_background = node["random_background"].as<bool>();
        convert_SHs_python = node["convert_SHs_python"].as<bool>();
        compute_cov3D_python = node["compute_cov3D_python"].as<bool>();
        lambda_erank = node["lambda_erank"].as<double>();
        scaling_scale = node["scaling_scale"].as<double>();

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
        enable_weighted_sampling = node["enable_weighted_sampling"] ? node["enable_weighted_sampling"].as<bool>() : false;
        weighted_sampling_ratio = node["weighted_sampling_ratio"] ? node["weighted_sampling_ratio"].as<double>() : 0.3;
        if (node["enable_random_sampling"])
            enable_random_sampling = node["enable_random_sampling"].as<bool>();
        else
            enable_random_sampling = node["enable_random_depth_sampling"] ? node["enable_random_depth_sampling"].as<bool>() : false;
        if (node["random_sampling_ratio"])
            random_sampling_ratio = node["random_sampling_ratio"].as<double>();
        else
            random_sampling_ratio = node["random_depth_sampling_ratio"] ? node["random_depth_sampling_ratio"].as<double>() : 0.3;

        enable_detail_weight_scaling = node["enable_detail_weight_scaling"] ? node["enable_detail_weight_scaling"].as<bool>() : true;
        detail_weight_scale_min = node["detail_weight_scale_min"] ? node["detail_weight_scale_min"].as<double>() : 0.5;
        detail_weight_scale_max = node["detail_weight_scale_max"] ? node["detail_weight_scale_max"].as<double>() : 2.0;
        detail_weight_scale_gamma = node["detail_weight_scale_gamma"] ? node["detail_weight_scale_gamma"].as<double>() : 1.5;

        enable_hole_filling = node["enable_hole_filling"] ? node["enable_hole_filling"].as<bool>() : true;
        hole_alpha_threshold = node["hole_alpha_threshold"] ? node["hole_alpha_threshold"].as<double>() : 0.3;
        hole_depth_variance_threshold = node["hole_depth_variance_threshold"] ? node["hole_depth_variance_threshold"].as<double>() : 0.05;
        hole_color_variance_threshold = node["hole_color_variance_threshold"] ? node["hole_color_variance_threshold"].as<double>() : 0.1;
        hole_scale_multiplier = node["hole_scale_multiplier"] ? node["hole_scale_multiplier"].as<double>() : 2.0;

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
    bool depth_completion;
    int patch_size;
    double max_depth;
    std::string engine_path;

    /// gaussian
    int sh_degree;
    bool white_background;
    bool random_background;
    bool convert_SHs_python;
    bool compute_cov3D_python;
    float lambda_erank;
    double scaling_scale;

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
    bool enable_weighted_sampling;
    double weighted_sampling_ratio;
    bool enable_random_sampling;
    double random_sampling_ratio;
    bool enable_detail_weight_scaling;
    double detail_weight_scale_min;
    double detail_weight_scale_max;
    double detail_weight_scale_gamma;
    bool enable_hole_filling;
    double hole_alpha_threshold;
    double hole_depth_variance_threshold;
    double hole_color_variance_threshold;
    double hole_scale_multiplier;

    bool apply_exposure;
    double exposure_lr;
    int skybox_points_num;
    int skybox_radius;
};

struct Frame 
{
    sensor_msgs::PointCloud2ConstPtr point_msg;
    geometry_msgs::PoseStampedConstPtr pose_msg;
    sensor_msgs::ImageConstPtr image_msg;
    sensor_msgs::ImageConstPtr depth_msg;
};