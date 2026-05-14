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

#include <memory>
#include <string>
#include <filesystem>
#include <fstream>
#include <algorithm>
#include <cmath>
#include <unordered_map>
#include <chrono>

#include <torch/torch.h>
#include <c10/cuda/CUDACachingAllocator.h>

#include <opencv2/core.hpp>
#include <opencv2/opencv.hpp>

#include "mapping.h"
#include "camera.h"
#include "eigen_utils.h"
#include "general_utils.h"
#include "optim_utils.h"
#include "tinyply.h"

#include "simple-knn/spatial.h"
#include "rasterizer/renderer.h"

#include "depth_completer.h"

const double C0 = 0.28209479177387814;
inline double RGB2SH(double color) {return (color - 0.5) / C0;}
inline torch::Tensor RGB2SH(torch::Tensor& rgb) {return (rgb - 0.5f) / C0;}

enum PointSourceType : uint8_t
{
    POINT_SOURCE_LIDAR = 0,
    POINT_SOURCE_DEPTH_COMPLETION = 1,
    POINT_SOURCE_BACKGROUND = 2,
};

struct EvalMetrics
{
    double train_psnr = 0.0;
    double train_ssim = 0.0;
    double train_lpips = 0.0;
    double novel_psnr = 0.0;
    double novel_ssim = 0.0;
    double novel_lpips = 0.0;
};

class Dataset
{
public:
    Dataset(const Params& prm)
      : fx_(prm.fx), fy_(prm.fy), cx_(prm.cx), cy_(prm.cy),
        select_every_k_frame_(prm.select_every_k_frame),
        max_keyframes_handled_(prm.max_keyframes_handled),
        depth_completion_(prm.depth_completion),
                orient_gaussians_with_normals_(prm.orient_gaussians_with_normals),
            patch_size_(prm.patch_size), max_depth_(prm.max_depth),
        rgb_edge_canny_low_(prm.rgb_edge_canny_low),
        rgb_edge_canny_high_(prm.rgb_edge_canny_high),
        depth_edge_canny_low_(prm.depth_edge_canny_low),
        depth_edge_canny_high_(prm.depth_edge_canny_high),
        rgb_only_edge_map_(prm.rgb_only_edge_map),
        tree_max_leaves_(prm.tree_max_leaves),
        tree_type_(prm.tree_type),
        tree_max_aspect_ratio_(prm.tree_max_aspect_ratio),
        coverage_rect_threshold_(prm.coverage_rect_threshold),
        tree_min_leaf_size_(prm.tree_min_leaf_size),
            all_frame_num_(0), is_keyframe_current_(false),
            process_only_selected_frame_(prm.process_only_selected_frame),
            selected_frame_number_(prm.selected_frame_number),
                t_tree_build_(0.0), t_tree_overlay_(0.0), t_tree_total_(0.0),
        depth_completer_(prm.engine_path, prm.width, prm.height) {}
        
    void addFrame(Frame& cur_frame);
    void setDepthOutputDir(const std::string& depth_output_dir)
    {
        depth_output_dir_ = depth_output_dir;
        if (!depth_output_dir_.empty())
        {
            std::filesystem::create_directories(depth_output_dir_);
        }
    }
    void setNormalOutputDir(const std::string& normal_output_dir)
    {
        normal_output_dir_ = normal_output_dir;
        if (!normal_output_dir_.empty())
        {
            std::filesystem::create_directories(normal_output_dir_);
        }
    }
    void setEdgeOutputDirs(const std::string& rgb_edge_output_dir,
                           const std::string& depth_edge_output_dir,
                           const std::string& combined_edge_output_dir)
    {
        rgb_edge_output_dir_ = rgb_edge_output_dir;
        depth_edge_output_dir_ = depth_edge_output_dir;
        combined_edge_output_dir_ = combined_edge_output_dir;
        if (!rgb_edge_output_dir_.empty())
        {
            std::filesystem::create_directories(rgb_edge_output_dir_);
        }
        if (!depth_edge_output_dir_.empty())
        {
            std::filesystem::create_directories(depth_edge_output_dir_);
        }
        if (!combined_edge_output_dir_.empty())
        {
            std::filesystem::create_directories(combined_edge_output_dir_);
        }
    }
    void setTreeOutputDirs(const std::string& rgb_tree_output_dir,
                           const std::string& depth_tree_output_dir,
                           const std::string& combined_tree_output_dir)
    {
        rgb_tree_output_dir_ = rgb_tree_output_dir;
        depth_tree_output_dir_ = depth_tree_output_dir;
        combined_tree_output_dir_ = combined_tree_output_dir;
        if (!rgb_tree_output_dir_.empty())
        {
            std::filesystem::create_directories(rgb_tree_output_dir_);
        }
        if (!depth_tree_output_dir_.empty())
        {
            std::filesystem::create_directories(depth_tree_output_dir_);
        }
        if (!combined_tree_output_dir_.empty())
        {
            std::filesystem::create_directories(combined_tree_output_dir_);
        }
    }
    void setCoverageOutputDir(const std::string& coverage_output_dir)
    {
        coverage_output_dir_ = coverage_output_dir;
        if (!coverage_output_dir_.empty())
        {
            std::filesystem::create_directories(coverage_output_dir_);
        }
    }
    void setCurrentCoverageMask(const cv::Mat& covered_mask)
    {
        if (covered_mask.empty())
        {
            current_coverage_mask_.release();
            return;
        }
        covered_mask.copyTo(current_coverage_mask_);
    }
    void clearCurrentCoverageMask()
    {
        current_coverage_mask_.release();
    }

public:
    double fx_;
    double fy_;
    double cx_;
    double cy_;

    int select_every_k_frame_;
    int max_keyframes_handled_;
    bool depth_completion_;
    bool orient_gaussians_with_normals_;
    int patch_size_;
    double max_depth_;
    double rgb_edge_canny_low_;
    double rgb_edge_canny_high_;
    double depth_edge_canny_low_;
    double depth_edge_canny_high_;
    bool rgb_only_edge_map_;
    int tree_max_leaves_;
    std::string tree_type_;
    double tree_max_aspect_ratio_;

    int all_frame_num_;
    bool is_keyframe_current_;
    bool process_only_selected_frame_;
    int selected_frame_number_;

    double t_tree_build_;
    double t_tree_overlay_;
    double t_tree_total_;

    Eigen::aligned_vector<Eigen::Matrix3d> R_wc_;
    Eigen::aligned_vector<Eigen::Vector3d> t_wc_;

    Eigen::aligned_vector<Eigen::Vector3d> pointcloud_;
    Eigen::aligned_vector<Eigen::Vector3d> pointcolor_;
    Eigen::aligned_vector<Eigen::Vector3d> pointnormal_;
    Eigen::aligned_vector<Eigen::Vector2d> pointleaf_size_;
    std::vector<float> pointdepth_;
    std::vector<uint8_t> pointsource_;
    std::vector<float> pointweight_;
    
    std::vector<std::shared_ptr<Camera>> train_cameras_;
    std::vector<std::shared_ptr<Camera>> test_cameras_;

    DepthCompleter depth_completer_;

    std::string depth_output_dir_;
    std::string normal_output_dir_;
    std::string rgb_edge_output_dir_;
    std::string depth_edge_output_dir_;
    std::string combined_edge_output_dir_;
    std::string rgb_tree_output_dir_;
    std::string depth_tree_output_dir_;
    std::string combined_tree_output_dir_;
    std::string coverage_output_dir_;
    cv::Mat current_coverage_mask_;
    double coverage_rect_threshold_;
    int tree_min_leaf_size_;
};


#define GAUSSIAN_MODEL_TENSORS_TO_VEC                        \
    this->Tensor_vec_xyz_ = {this->xyz_};                    \
    this->Tensor_vec_feature_dc_ = {this->features_dc_};     \
    this->Tensor_vec_feature_rest_ = {this->features_rest_}; \
    this->Tensor_vec_opacity_ = {this->opacity_};            \
    this->Tensor_vec_scaling_ = {this->scaling_};            \
    this->Tensor_vec_rotation_ = {this->rotation_};          \
    this->Tensor_vec_exposure_ = {this->exposure_};

#define GAUSSIAN_MODEL_INIT_TENSORS(device_type)                                             \
    this->xyz_ = torch::empty(0, torch::TensorOptions().device(device_type));                \
    this->features_dc_ = torch::empty(0, torch::TensorOptions().device(device_type));        \
    this->features_rest_ = torch::empty(0, torch::TensorOptions().device(device_type));      \
    this->scaling_ = torch::empty(0, torch::TensorOptions().device(device_type));            \
    this->rotation_ = torch::empty(0, torch::TensorOptions().device(device_type));           \
    this->opacity_ = torch::empty(0, torch::TensorOptions().device(device_type));            \
    this->exposure_ = torch::empty(0, torch::TensorOptions().device(device_type));           \
    GAUSSIAN_MODEL_TENSORS_TO_VEC

class GaussianModel
{
public:
    GaussianModel(const Params& prm);

    torch::Tensor getScaling();
    torch::Tensor getRotation();
    torch::Tensor getXYZ();
    torch::Tensor getFeaturesDc();
    torch::Tensor getFeaturesRest();
    torch::Tensor getOpacity();
    torch::Tensor getCovariance(int scaling_modifier);

    torch::Tensor getExposure();

    void initialize(const std::shared_ptr<Dataset>& dataset);
    void saveMap(const std::string& result_path, const std::string& map_name_suffix = "");

    void trainingSetup();

    void densificationPostfix(
        torch::Tensor& new_xyz,
        torch::Tensor& new_features_dc,
        torch::Tensor& new_features_rest,
        torch::Tensor& new_opacities,
        torch::Tensor& new_scaling,
        torch::Tensor& new_rotation);

public:
    int sh_degree_;
    bool white_background_;
    bool random_background_;
    bool convert_SHs_python_;
    bool compute_cov3D_python_;
    double lambda_erank_;
    double initial_opacity_;
    double splat_scale_multiplier_;

    double position_lr_;
    double feature_lr_;
    double opacity_lr_;
    double scaling_lr_;
    double rotation_lr_;
    double lambda_dssim_;
    bool optimize_depth_;
    double lambda_depth_;
    bool iteration_decay_;
    int optimization_max_iters_;
    bool save_snapshot_images_;
    std::unordered_map<std::string, int> frame_optimization_counts_;

    bool apply_exposure_;
    double exposure_lr_;
    int skybox_points_num_;
    int skybox_radius_;
    double coverage_alpha_threshold_;
    bool orient_gaussians_with_normals_;


    torch::Tensor xyz_;
    torch::Tensor features_dc_;
    torch::Tensor features_rest_;
    torch::Tensor scaling_;
    torch::Tensor rotation_;
    torch::Tensor opacity_;
    
    torch::Tensor exposure_;

    std::vector<torch::Tensor> Tensor_vec_xyz_,
                               Tensor_vec_feature_dc_,
                               Tensor_vec_feature_rest_,
                               Tensor_vec_opacity_,
                               Tensor_vec_scaling_ ,
                               Tensor_vec_rotation_,
                               Tensor_vec_exposure_;

    std::shared_ptr<torch::optim::Adam> optimizer_;
    std::shared_ptr<SparseGaussianAdam> sparse_optimizer_;

    std::shared_ptr<torch::optim::Adam> exposure_optimizer_;

    bool is_init_;

    uint64_t inserted_from_lidar_;
    uint64_t inserted_from_depth_completion_;

    torch::Tensor bg_;

    std::chrono::steady_clock::time_point t_start_;
    std::chrono::steady_clock::time_point t_end_;
    double t_forward_;
    double t_backward_;
    double t_step_;
    double t_optlist_;
    double t_tocuda_;
    double t_snapshot_;
};

void extend(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc);
double optimize(const std::shared_ptr<Dataset>& dataset,
                std::shared_ptr<GaussianModel>& pc,
                const std::string& intermediate_output_root,
                bool save_snapshot_images,
                const std::string& lpips_path);
EvalMetrics evaluateVisualQuality(const std::shared_ptr<Dataset>& dataset,
                                  std::shared_ptr<GaussianModel>& pc,
                                  const std::string& result_path,
                                  const std::string& lpips_path);