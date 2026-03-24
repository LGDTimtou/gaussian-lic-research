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

#include "gaussian.h"
#include "tensor_utils.h"
#include "loss_utils.h"

#include <tf/tf.h>
#include <tf/transform_broadcaster.h>
#include <tf_conversions/tf_eigen.h>

#include <sstream>
#include <iomanip>
#include <random>
#include <algorithm>
#include <iterator>
#include <filesystem>
#include <algorithm>
#include <chrono>
#include <limits>
#include <torch/script.h>
#include <memory>

namespace fs = std::filesystem;

struct PixelPosition 
{
    int u, v;
};

namespace {
constexpr float kFlatDetailThreshold = 0.08f;
constexpr float kFlatScaleMultiplier = 6.0f;
}

std::vector<int> weightedSampleIndices(const std::vector<int>& candidate_indices,
                                       const std::vector<float>& point_weights,
                                       int sample_count)
{
    if (sample_count <= 0 || candidate_indices.empty()) return {};
    if (sample_count >= static_cast<int>(candidate_indices.size())) return candidate_indices;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<double> uniform01(1e-12, 1.0);

    using KeyedIndex = std::pair<double, int>;  // (key, point_index)
    auto cmp = [](const KeyedIndex& a, const KeyedIndex& b) { return a.first > b.first; };
    std::priority_queue<KeyedIndex, std::vector<KeyedIndex>, decltype(cmp)> min_heap(cmp);

    for (int idx : candidate_indices)
    {
        double w = std::max(static_cast<double>(point_weights[idx]), 1e-8);
        double u = uniform01(gen);
        double key = std::pow(u, 1.0 / w);

        if (static_cast<int>(min_heap.size()) < sample_count)
        {
            min_heap.emplace(key, idx);
        }
        else if (key > min_heap.top().first)
        {
            min_heap.pop();
            min_heap.emplace(key, idx);
        }
    }

    std::vector<int> sampled;
    sampled.reserve(sample_count);
    while (!min_heap.empty())
    {
        sampled.push_back(min_heap.top().second);
        min_heap.pop();
    }
    std::sort(sampled.begin(), sampled.end());
    return sampled;
}

std::vector<int> randomSampleIndices(const std::vector<int>& candidate_indices,
                                     int sample_count)
{
    if (sample_count <= 0 || candidate_indices.empty()) return {};
    if (sample_count >= static_cast<int>(candidate_indices.size())) return candidate_indices;

    std::vector<int> sampled = candidate_indices;
    std::random_device rd;
    std::mt19937 gen(rd());
    std::shuffle(sampled.begin(), sampled.end(), gen);
    sampled.resize(sample_count);
    std::sort(sampled.begin(), sampled.end());
    return sampled;
}

std::vector<PixelPosition> selectFromDepthCompletion(const cv::Mat& depth_A, const cv::Mat& depth_B, int patch_size = 20) 
{
    CV_Assert(depth_A.size() == depth_B.size());
    CV_Assert(depth_A.type() == depth_B.type());
    
    int H = depth_A.rows;
    int W = depth_A.cols;
    std::vector<PixelPosition> result;
    result.reserve((H / patch_size) * (W / patch_size));

    for (int i = 0; i < H; i += patch_size) 
    {
        for (int j = 0; j < W; j += patch_size) 
        {
            int h_end = std::min(i + patch_size, H);
            int w_end = std::min(j + patch_size, W);
            
            bool has_valid_A = false;
            bool has_valid_B = false;
            float min_val = std::numeric_limits<float>::max();
            PixelPosition min_pos;
            
            for (int y = i; y < h_end; ++y) 
            {
                const float* ptr_A = depth_A.ptr<float>(y);
                const float* ptr_B = depth_B.ptr<float>(y);
                
                for (int x = j; x < w_end; ++x) 
                {
                    if (ptr_A[x] > 0) 
                    {
                        has_valid_A = true;
                        y = h_end;
                        break;
                    }
                    
                    if (ptr_B[x] > 0) 
                    {
                        has_valid_B = true;
                        if (ptr_B[x] < min_val) 
                        {
                            min_val = ptr_B[x];
                            min_pos = {x, y};
                        }
                    }
                }
            }
            
            if (has_valid_A || !has_valid_B) 
            {
                continue;
            }
            
            result.push_back(min_pos);
        }
    }
    
    return result;
}

void Dataset::addFrame(Frame& cur_frame)
{
    const bool use_weighted_sampling = enable_weighted_sampling_;
    const bool use_random_sampling = (!use_weighted_sampling) && enable_random_sampling_;

    /// image
    cv_bridge::CvImagePtr cv_ptr;
    cv_ptr = cv_bridge::toCvCopy(cur_frame.image_msg, sensor_msgs::image_encodings::BGR8);
    cv::Mat image_bgr = cv_ptr->image;
    cv::Mat image_rgb;
    cv::cvtColor(image_bgr, image_rgb, cv::COLOR_BGR2RGB);  // 0-255
    image_rgb.convertTo(image_rgb, CV_32FC3, 1.0f / 255.0f);  // 0-1

    /// depth
    cv_bridge::CvImagePtr dp_ptr;
    dp_ptr = cv_bridge::toCvCopy(cur_frame.depth_msg, sensor_msgs::image_encodings::TYPE_32FC1);
    cv::Mat depth_map = dp_ptr->image;  // metric float32

    cv::Mat depth_log = cv::Mat::zeros(depth_map.size(), CV_32FC1);
    cv::Mat valid_depth_mask = depth_map > 0;
    cv::Mat safe_depth = depth_map.clone();
    safe_depth.setTo(1e-6f, safe_depth <= 0);
    cv::log(safe_depth, depth_log);
    depth_log.setTo(0, ~valid_depth_mask);
    cv::Mat grad_x, grad_y, depth_gradient;
    cv::Sobel(depth_log, grad_x, CV_32F, 1, 0, 3);
    cv::Sobel(depth_log, grad_y, CV_32F, 0, 1, 3);
    cv::magnitude(grad_x, grad_y, depth_gradient);
    double grad_max = 0;
    cv::minMaxLoc(depth_gradient, nullptr, &grad_max);
    if (grad_max > 1e-8) depth_gradient /= grad_max;

    cv::Mat gray_image;
    cv::cvtColor(image_rgb, gray_image, cv::COLOR_RGB2GRAY);
    cv::Mat color_grad_x, color_grad_y, color_gradient;
    cv::Sobel(gray_image, color_grad_x, CV_32F, 1, 0, 3);
    cv::Sobel(gray_image, color_grad_y, CV_32F, 0, 1, 3);
    cv::magnitude(color_grad_x, color_grad_y, color_gradient);
    double color_grad_max = 0;
    cv::minMaxLoc(color_gradient, nullptr, &color_grad_max);
    if (color_grad_max > 1e-8) color_gradient /= color_grad_max;

    auto get_detail_weight = [&](int u, int v) -> float
    {
        if (u < 0 || u >= depth_map.cols || v < 0 || v >= depth_map.rows) return 1e-6f;
        if (depth_map.at<float>(v, u) <= 0) return 1e-6f;
        float depth_w = depth_gradient.at<float>(v, u);
        float color_w = color_gradient.at<float>(v, u);
        float detail_w = std::max(depth_w, color_w);
        return std::max(detail_w, 1e-6f);
    };

    /// pose
    Eigen::Quaterniond q_wc;
    Eigen::Vector3d t_wc;
    tf::quaternionMsgToEigen(cur_frame.pose_msg->pose.orientation, q_wc);
    tf::pointMsgToEigen(cur_frame.pose_msg->pose.position, t_wc);
    R_wc_.push_back(q_wc.toRotationMatrix());
    t_wc_.push_back(t_wc);

    /// point
    // Depth-only sampling modes skip LiDAR point insertion.
    if (!use_weighted_sampling && !use_random_sampling)
    {
        pcl::PointCloud<pcl::PointXYZRGB>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZRGB>);
        pcl::fromROSMsg(*cur_frame.point_msg, *cloud);
        for (const auto& pt : cloud->points)
        {
            pointcloud_.emplace_back(Eigen::Vector3d(pt.x, pt.y, pt.z));
            pointcolor_.emplace_back(Eigen::Vector3d(pt.r, pt.g, pt.b) / 255.0);
            pointsource_.emplace_back(POINT_SOURCE_LIDAR);
            Eigen::Matrix3d R_cw = q_wc.toRotationMatrix().transpose();
            Eigen::Vector3d t_cw = - R_cw * t_wc;
            Eigen::Vector3d pt_c = R_cw * pointcloud_.back() + t_cw;
            assert(pt_c(2) > 0);
            pointdepth_.push_back(static_cast<float>(pt_c(2)));

            int u = static_cast<int>(fx_ * pt_c(0) / pt_c(2) + cx_);
            int v = static_cast<int>(fy_ * pt_c(1) / pt_c(2) + cy_);
            pointweight_.push_back(get_detail_weight(u, v));
        }
    }

    /// train & test
    int width = image_rgb.cols, height = image_rgb.rows;
    if ((all_frame_num_ + 1) % select_every_k_frame_ == 0)
    {
        is_keyframe_current_ = true;
        std::shared_ptr<Camera> cam = std::make_shared<Camera>();

        if (use_weighted_sampling || use_random_sampling)
        {
            // Process raw depth map directly without SPNet
            // Iterate over all valid depth pixels and create points
            for (int v = 0; v < depth_map.rows; ++v)
            {
                for (int u = 0; u < depth_map.cols; ++u)
                {
                    float depth = depth_map.at<float>(v, u);
                    if (depth <= 0 || depth > max_depth_) continue;

                    cv::Vec3f color = image_rgb.at<cv::Vec3f>(v, u);
                    Eigen::Vector3d eigen_color(color[0], color[1], color[2]);

                    Eigen::Vector3d cam_point((u - cx_) * depth / fx_, 
                                            (v - cy_) * depth / fy_, 
                                            depth);
                    Eigen::Vector3d world_point = q_wc * cam_point + t_wc;

                    pointcloud_.emplace_back(world_point);
                    pointcolor_.emplace_back(eigen_color);
                    pointdepth_.emplace_back(static_cast<float>(depth));
                    pointsource_.emplace_back(POINT_SOURCE_DEPTH_COMPLETION);
                    pointweight_.push_back(get_detail_weight(u, v));
                }
            }
        }
        else if (depth_completion_)
        {
            cv::Mat completed_depth;  // metric float32
            completed_depth = depth_completer_.complete(image_rgb, depth_map);

            cv::Mat mask_known = depth_map > 0;  // 0/255 uint8
            cv::Mat completed_depth_known;
            completed_depth.copyTo(completed_depth_known, mask_known);
            cv::Mat depth_difference = completed_depth_known - depth_map;
            double mean_depth_difference = cv::mean(depth_difference, mask_known)[0];

            if (std::abs(mean_depth_difference) < 0.1)
            {
                // wanted_depth：non-edge && positive
                cv::Mat depth_gradient_x, depth_gradient_y;
                cv::Sobel(completed_depth, depth_gradient_x, CV_32F, 1, 0, 3);
                cv::Sobel(completed_depth, depth_gradient_y, CV_32F, 0, 1, 3);
                cv::Mat depth_edges;
                cv::magnitude(depth_gradient_x, depth_gradient_y, depth_edges);
                double edge_threshold = 0.1;
                cv::Mat mask_not_edges = depth_edges < edge_threshold;  // 0/255 uint8
                completed_depth -= mean_depth_difference;
                cv::Mat mask = (completed_depth > 0) & mask_not_edges;  // 0/255 uint8
                cv::Mat wanted_depth;
                completed_depth.copyTo(wanted_depth, mask);

                // select
                std::vector<PixelPosition> new_positions = selectFromDepthCompletion(depth_map, wanted_depth, patch_size_);
                for (const auto& pt : new_positions) 
                {
                    int u = pt.u, v = pt.v;
                    float depth = wanted_depth.at<float>(v, u);
                    assert(depth > 0);
                    if (depth > max_depth_) continue;

                    cv::Vec3f color = image_rgb.at<cv::Vec3f>(v, u);
                    Eigen::Vector3d eigen_color(color[0], color[1], color[2]);

                    Eigen::Vector3d cam_point((u - cx_) * depth / fx_, 
                                            (v - cy_) * depth / fy_, 
                                            depth);
                    Eigen::Vector3d world_point = q_wc * cam_point + t_wc;

                    pointcloud_.emplace_back(world_point);
                    pointcolor_.emplace_back(eigen_color);
                    pointdepth_.emplace_back(static_cast<float>(depth));
                    pointsource_.emplace_back(POINT_SOURCE_DEPTH_COMPLETION);
                    pointweight_.push_back(get_detail_weight(u, v));
                }
            }
            else
            {
                // std::cout << "[bef vs aft diff]: " << mean_depth_difference << " m" << std::endl;
            }
        }

        if (use_weighted_sampling)
        {
            int n_points = static_cast<int>(pointcloud_.size());
            std::vector<int> candidate_indices;
            candidate_indices.reserve(n_points);

            for (int i = 0; i < n_points; ++i)
            {
                candidate_indices.push_back(i);
            }

            int sampled_count = static_cast<int>(std::ceil(weighted_sampling_ratio_ * candidate_indices.size()));
            sampled_count = std::max(1, sampled_count);
            sampled_count = std::min(sampled_count, static_cast<int>(candidate_indices.size()));

            std::vector<int> sampled_indices = weightedSampleIndices(candidate_indices, pointweight_, sampled_count);
            std::vector<uint8_t> keep_flags(n_points, 0);
            for (int idx : sampled_indices) keep_flags[idx] = 1;

            Eigen::aligned_vector<Eigen::Vector3d> sampled_pointcloud;
            Eigen::aligned_vector<Eigen::Vector3d> sampled_pointcolor;
            std::vector<float> sampled_pointdepth;
            std::vector<uint8_t> sampled_pointsource;
            std::vector<float> sampled_pointweight;
            sampled_pointcloud.reserve(sampled_indices.size());
            sampled_pointcolor.reserve(sampled_indices.size());
            sampled_pointdepth.reserve(sampled_indices.size());
            sampled_pointsource.reserve(sampled_indices.size());
            sampled_pointweight.reserve(sampled_indices.size());

            for (int i = 0; i < n_points; ++i)
            {
                if (!keep_flags[i]) continue;
                sampled_pointcloud.emplace_back(pointcloud_[i]);
                sampled_pointcolor.emplace_back(pointcolor_[i]);
                sampled_pointdepth.emplace_back(pointdepth_[i]);
                sampled_pointsource.emplace_back(pointsource_[i]);
                sampled_pointweight.emplace_back(pointweight_[i]);
            }

            std::cout << "\033[1;35m Weighted sample " << sampled_indices.size()
                      << "/" << n_points << " points"
                      << ""
                      << "\033[0m";

            pointcloud_.swap(sampled_pointcloud);
            pointcolor_.swap(sampled_pointcolor);
            pointdepth_.swap(sampled_pointdepth);
            pointsource_.swap(sampled_pointsource);
            pointweight_.swap(sampled_pointweight);
        }
        else if (use_random_sampling)
        {
            int n_points = static_cast<int>(pointcloud_.size());
            std::vector<int> candidate_indices;
            candidate_indices.reserve(n_points);

            for (int i = 0; i < n_points; ++i)
            {
                candidate_indices.push_back(i);
            }

            int sampled_count = static_cast<int>(std::ceil(random_sampling_ratio_ * candidate_indices.size()));
            sampled_count = std::max(1, sampled_count);
            sampled_count = std::min(sampled_count, static_cast<int>(candidate_indices.size()));

            std::vector<int> sampled_indices = randomSampleIndices(candidate_indices, sampled_count);
            std::vector<uint8_t> keep_flags(n_points, 0);
            for (int idx : sampled_indices) keep_flags[idx] = 1;

            Eigen::aligned_vector<Eigen::Vector3d> sampled_pointcloud;
            Eigen::aligned_vector<Eigen::Vector3d> sampled_pointcolor;
            std::vector<float> sampled_pointdepth;
            std::vector<uint8_t> sampled_pointsource;
            std::vector<float> sampled_pointweight;
            sampled_pointcloud.reserve(sampled_indices.size());
            sampled_pointcolor.reserve(sampled_indices.size());
            sampled_pointdepth.reserve(sampled_indices.size());
            sampled_pointsource.reserve(sampled_indices.size());
            sampled_pointweight.reserve(sampled_indices.size());

            for (int i = 0; i < n_points; ++i)
            {
                if (!keep_flags[i]) continue;
                sampled_pointcloud.emplace_back(pointcloud_[i]);
                sampled_pointcolor.emplace_back(pointcolor_[i]);
                sampled_pointdepth.emplace_back(pointdepth_[i]);
                sampled_pointsource.emplace_back(pointsource_[i]);
                sampled_pointweight.emplace_back(pointweight_[i]);
            }

            std::cout << "\033[1;35m Random sample " << sampled_indices.size()
                      << "/" << n_points << " points"
                      << ""
                      << "\033[0m";

            pointcloud_.swap(sampled_pointcloud);
            pointcolor_.swap(sampled_pointcolor);
            pointdepth_.swap(sampled_pointdepth);
            pointsource_.swap(sampled_pointsource);
            pointweight_.swap(sampled_pointweight);
        }

        cam->original_image_ = tensor_utils::cvMat2TorchTensor_Float32(image_rgb, torch::kCPU, true);
        cam->original_depth_ = tensor_utils::cvMat2TorchTensor_Float32(depth_map, torch::kCPU, true);
        
        std::stringstream ss;
        ss << std::setw(4) << std::setfill('0') << all_frame_num_;
        std::string formatted_str = ss.str();
        cam->image_name_ = "train_" + formatted_str + ".jpg";

        cam->setIntrinsic(width, height, fx_, fy_, cx_, cy_);
        cam->setPose(q_wc.toRotationMatrix(), t_wc);

        train_cameras_.emplace_back(cam);
    }
    else
    {
        is_keyframe_current_ = false;
        std::shared_ptr<Camera> cam = std::make_shared<Camera>();

        cam->original_image_ = tensor_utils::cvMat2TorchTensor_Float32(image_rgb, torch::kCPU);
        cam->original_depth_ = tensor_utils::cvMat2TorchTensor_Float32(depth_map, torch::kCPU);

        std::stringstream ss;
        ss << std::setw(4) << std::setfill('0') << all_frame_num_;
        std::string formatted_str = ss.str();
        cam->image_name_ = "test_" + formatted_str + ".jpg";

        cam->setIntrinsic(width, height, fx_, fy_, cx_, cy_);
        cam->setPose(q_wc.toRotationMatrix(), t_wc);

        test_cameras_.emplace_back(cam);
    }

    all_frame_num_ += 1;
}

GaussianModel::GaussianModel(const Params& prm)
{
    sh_degree_ = prm.sh_degree;
    white_background_ = prm.white_background;
    random_background_ = prm.random_background;
    convert_SHs_python_ = prm.convert_SHs_python;
    compute_cov3D_python_ = prm.compute_cov3D_python;
    lambda_erank_ = prm.lambda_erank;
    scaling_scale_ = prm.scaling_scale;

    position_lr_ = prm.position_lr;
    feature_lr_ = prm.feature_lr;
    opacity_lr_ = prm.opacity_lr;
    scaling_lr_ = prm.scaling_lr;
    rotation_lr_ = prm.rotation_lr;
    lambda_dssim_ = prm.lambda_dssim;
    optimize_depth_ = prm.optimize_depth;
    lambda_depth_ = prm.lambda_depth;
    iteration_decay_ = prm.iteration_decay;

    apply_exposure_ = prm.apply_exposure;
    exposure_lr_ = prm.exposure_lr;
    skybox_points_num_ = prm.skybox_points_num;
    skybox_radius_ = prm.skybox_radius;

    auto device_type = torch::kCUDA;
    GAUSSIAN_MODEL_INIT_TENSORS(device_type)

    is_init_ = false;

    inserted_from_lidar_ = 0;
    inserted_from_depth_completion_ = 0;

    t_forward_ = 0;
    t_backward_ = 0;
    t_step_ = 0;
    t_optlist_ = 0;
    t_tocuda_ = 0;
}

torch::Tensor GaussianModel::getScaling()
{
    return torch::exp(scaling_);
}

torch::Tensor GaussianModel::getRotation()
{
    return torch::nn::functional::normalize(rotation_);
}

torch::Tensor GaussianModel::getXYZ()
{
    return xyz_;
}

torch::Tensor GaussianModel::getFeaturesDc()
{
    return features_dc_;
}

torch::Tensor GaussianModel::getFeaturesRest()
{
    return features_rest_;
}

torch::Tensor GaussianModel::getOpacity()
{
    return torch::sigmoid(opacity_);
}

torch::Tensor GaussianModel::getCovariance(int scaling_modifier)
{
    // build_rotation
    auto r = this->rotation_;
    auto R = general_utils::build_rotation(r);

    // build_scaling_rotation(scaling_modifier * scaling(Activation), rotation(_))
    auto s = scaling_modifier * this->getScaling();
    auto L = torch::zeros({s.size(0), 3, 3}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA));
    L.select(1, 0).select(1, 0).copy_(s.index({torch::indexing::Slice(), 0}));
    L.select(1, 1).select(1, 1).copy_(s.index({torch::indexing::Slice(), 1}));
    L.select(1, 2).select(1, 2).copy_(s.index({torch::indexing::Slice(), 2}));
    L = R.matmul(L); // L = R @ L

    // build_covariance_from_scaling_rotation
    auto actual_covariance = L.matmul(L.transpose(1, 2));
    // strip_symmetric
    // strip_lowerdiag
    auto symm_uncertainty = torch::zeros({actual_covariance.size(0), 6}, torch::TensorOptions().dtype(torch::kFloat).device(torch::kCUDA));

    symm_uncertainty.select(1, 0).copy_(actual_covariance.index({torch::indexing::Slice(), 0, 0}));
    symm_uncertainty.select(1, 1).copy_(actual_covariance.index({torch::indexing::Slice(), 0, 1}));
    symm_uncertainty.select(1, 2).copy_(actual_covariance.index({torch::indexing::Slice(), 0, 2}));
    symm_uncertainty.select(1, 3).copy_(actual_covariance.index({torch::indexing::Slice(), 1, 1}));
    symm_uncertainty.select(1, 4).copy_(actual_covariance.index({torch::indexing::Slice(), 1, 2}));
    symm_uncertainty.select(1, 5).copy_(actual_covariance.index({torch::indexing::Slice(), 2, 2}));

    return symm_uncertainty;
}

torch::Tensor GaussianModel::getExposure()
{
    return exposure_;
}

void GaussianModel::initialize(const std::shared_ptr<Dataset>& dataset)
{
    /// foreground
    int num = static_cast<int>(dataset->pointcloud_.size());
    assert(num > 0);
    assert(dataset->pointsource_.size() == dataset->pointcloud_.size());
    assert(dataset->pointweight_.size() == dataset->pointcloud_.size());
    torch::Tensor fused_point_cloud = torch::zeros({num, 3}, torch::kFloat32).cuda();  // (n, 3)
    int deg_2 = (sh_degree_ + 1) * (sh_degree_ + 1);
    torch::Tensor features = torch::zeros({num, 3, deg_2}, torch::kFloat32).cuda();  // (n, 3, 16)
    torch::Tensor scales = torch::zeros({num}, torch::kFloat32).cuda();

    double f = (dataset->fx_ + dataset->fy_) / 2;
    uint64_t init_from_lidar = 0;
    uint64_t init_from_depth = 0;
    for (int i = 0; i < num; ++i) 
    {
        auto& pt_w = dataset->pointcloud_[i];
        auto& color = dataset->pointcolor_[i];
        if (dataset->pointsource_[i] == POINT_SOURCE_DEPTH_COMPLETION) ++init_from_depth;
        else ++init_from_lidar;
        fused_point_cloud.index({i, 0}) = pt_w.x();
        fused_point_cloud.index({i, 1}) = pt_w.y();
        fused_point_cloud.index({i, 2}) = pt_w.z();
        features.index({i, 0, 0}) = RGB2SH(color.x());
        features.index({i, 1, 0}) = RGB2SH(color.y());
        features.index({i, 2, 0}) = RGB2SH(color.z());

        double d = dataset->pointdepth_[i];
        float w = std::clamp(dataset->pointweight_[i], 0.0f, 1.0f);
        double init_scale;
        if (dataset->enable_detail_weight_scaling_) {
            float detail_mult = dataset->detail_weight_scale_min_ +
                                std::pow(1.0f - w, dataset->detail_weight_scale_gamma_) *
                                (dataset->detail_weight_scale_max_ - dataset->detail_weight_scale_min_);
            if (w < kFlatDetailThreshold)
            {
                detail_mult = std::max(detail_mult, kFlatScaleMultiplier);
            }
            init_scale = scaling_scale_ * d / f * static_cast<double>(detail_mult);
        } else {
            init_scale = scaling_scale_ * d / f;
        }
        scales.index({i}) = std::log(std::max(init_scale, 1e-8));
    }
    scales = scales.unsqueeze(1).repeat({1, 3});  // (n, 3)
    torch::Tensor rots = torch::zeros({num, 4}, torch::kFloat32).cuda();  // (n, 4)
    rots.index({torch::indexing::Slice(), 0}) = 1;
    torch::Tensor opacities = general_utils::inverse_sigmoid(0.1f * torch::ones({num, 1}, torch::kFloat32).cuda());  // (n, 1)

    /// sky
    if (skybox_points_num_ > 0)
    {
        int num = skybox_points_num_;
        double radius = skybox_radius_;
        torch::Tensor pi = torch::acos(torch::tensor(-1.0, torch::kFloat32).cuda());
        torch::Tensor theta = 2.0 * pi * torch::rand({num}, torch::kFloat32).cuda();
        torch::Tensor phi = torch::acos(1.0 - 1.4 * torch::rand({num}, torch::kFloat32).cuda());
        torch::Tensor sky_fused_point_cloud = torch::zeros({num, 3}, torch::kFloat32).cuda();
        sky_fused_point_cloud.index({torch::indexing::Slice(), 0}) = radius * 10 * torch::cos(theta) * torch::sin(phi);
        sky_fused_point_cloud.index({torch::indexing::Slice(), 1}) = radius * 10 * torch::sin(theta) * torch::sin(phi);
        sky_fused_point_cloud.index({torch::indexing::Slice(), 2}) = radius * 10 * torch::cos(phi);

        torch::Tensor sky_features = torch::zeros({num, 3, deg_2}, torch::kFloat32).cuda();
        sky_features.index({torch::indexing::Slice(), 0, 0}) = 0.7;
        sky_features.index({torch::indexing::Slice(), 1, 0}) = 0.8;
        sky_features.index({torch::indexing::Slice(), 2, 0}) = 0.95;

        torch::Tensor point_cloud_copy = sky_fused_point_cloud.clone();
        torch::Tensor dist2 = torch::clamp_min(distCUDA2(point_cloud_copy), 0.0000001);
        torch::Tensor sky_scales = torch::log(torch::sqrt(dist2));
        sky_scales = sky_scales.unsqueeze(1).repeat({1, 3});
        torch::Tensor sky_rots = torch::zeros({num, 4}, torch::kFloat32).cuda();
        sky_rots.index({torch::indexing::Slice(), 0}) = 1;
        torch::Tensor sky_opacities = general_utils::inverse_sigmoid(0.7f * torch::ones({num, 1}, torch::kFloat32).cuda());

        fused_point_cloud = torch::cat({sky_fused_point_cloud, fused_point_cloud}, 0);
        features = torch::cat({sky_features, features}, 0);
        scales = torch::cat({sky_scales, scales}, 0);
        rots = torch::cat({sky_rots, rots}, 0);
        opacities = torch::cat({sky_opacities, opacities}, 0);
    }

    this->xyz_ = fused_point_cloud.requires_grad_();  // (n, 3)
    // this->xyz_ = fused_point_cloud.requires_grad_(false);  // fix xyz
    this->features_dc_ = features.index({torch::indexing::Slice(),
                          torch::indexing::Slice(),
                          torch::indexing::Slice(0, 1)}).transpose(1, 2).contiguous().requires_grad_();  // (n, 1, 3)
    this->features_rest_ = features.index({torch::indexing::Slice(),
                          torch::indexing::Slice(),
                          torch::indexing::Slice(1, features.size(2))}).transpose(1, 2).contiguous().requires_grad_();  // (n, 15, 3)
    this->scaling_ = scales.requires_grad_();  // (n, 3)
    this->rotation_ = rots.requires_grad_();  // (n, 4)
    this->opacity_ = opacities.requires_grad_();  // (n, 1)

    if (apply_exposure_)
    {
        torch::Tensor exposure = torch::eye(3, torch::kFloat32).cuda();
        exposure = torch::cat({exposure, torch::zeros({3, 1}, torch::kFloat32).cuda()}, 1);
        this->exposure_ = exposure.requires_grad_();  // (3, 4)
    }

    GAUSSIAN_MODEL_TENSORS_TO_VEC
    
    std::cout << std::fixed << std::setprecision(2) 
              << "\033[1;37m Init Map with " 
              << double(fused_point_cloud.size(0)) / 10000 << "w GS" 
              << ",\033[0m"
              << " [LiDAR: " << init_from_lidar
              << ", Depth: " << init_from_depth << "]";

    inserted_from_lidar_ += init_from_lidar;
    inserted_from_depth_completion_ += init_from_depth;

    dataset->pointcloud_.clear();
    dataset->pointcolor_.clear();
    dataset->pointdepth_.clear();
    dataset->pointsource_.clear();
    dataset->pointweight_.clear();
}

void GaussianModel::saveMap(const std::string& result_path, const std::string& map_name_suffix)
{
    std::string pc_path = result_path + "/point_cloud";
    if (!map_name_suffix.empty())
    {
        pc_path += map_name_suffix;
    }
    pc_path += ".ply";

    torch::Tensor xyz = this->xyz_.index({torch::indexing::Slice(skybox_points_num_)}).detach().cpu();
    // torch::Tensor normals = torch::zeros_like(xyz);
    torch::Tensor f_dc = this->features_dc_.index({torch::indexing::Slice(skybox_points_num_)}).detach().transpose(1, 2).flatten(1).contiguous().cpu();
    torch::Tensor f_rest = this->features_rest_.index({torch::indexing::Slice(skybox_points_num_)}).detach().transpose(1, 2).flatten(1).contiguous().cpu();
    torch::Tensor opacities = this->opacity_.index({torch::indexing::Slice(skybox_points_num_)}).detach().cpu();
    torch::Tensor scale = this->scaling_.index({torch::indexing::Slice(skybox_points_num_)}).detach().cpu();
    torch::Tensor rotation = this->rotation_.index({torch::indexing::Slice(skybox_points_num_)}).detach().cpu();

    std::filebuf fb_binary;
    fb_binary.open(pc_path, std::ios::out | std::ios::binary);
    std::ostream outstream_binary(&fb_binary);

    tinyply::PlyFile result_file;

    // xyz
    result_file.add_properties_to_element(
        "vertex", {"x", "y", "z"},
        tinyply::Type::FLOAT32, xyz.size(0),
        reinterpret_cast<uint8_t*>(xyz.data_ptr<float>()),
        tinyply::Type::INVALID, 0);

    // // normals
    // result_file.add_properties_to_element(
    //     "vertex", {"nx", "ny", "nz"},
    //     tinyply::Type::FLOAT32, normals.size(0),
    //     reinterpret_cast<uint8_t*>(normals.data_ptr<float>()),
    //     tinyply::Type::INVALID, 0);

    // f_dc
    std::size_t n_f_dc = this->features_dc_.size(1) * this->features_dc_.size(2);
    std::vector<std::string> property_names_f_dc(n_f_dc);
    for (int i = 0; i < n_f_dc; ++i)
        property_names_f_dc[i] = "f_dc_" + std::to_string(i);

    result_file.add_properties_to_element(
        "vertex", property_names_f_dc,
        tinyply::Type::FLOAT32, this->features_dc_.size(0),
        reinterpret_cast<uint8_t*>(f_dc.data_ptr<float>()),
        tinyply::Type::INVALID, 0);

    // f_rest
    std::size_t n_f_rest = this->features_rest_.size(1) * this->features_rest_.size(2);
    std::vector<std::string> property_names_f_rest(n_f_rest);
    for (int i = 0; i < n_f_rest; ++i)
        property_names_f_rest[i] = "f_rest_" + std::to_string(i);

    result_file.add_properties_to_element(
        "vertex", property_names_f_rest,
        tinyply::Type::FLOAT32, this->features_rest_.size(0),
        reinterpret_cast<uint8_t*>(f_rest.data_ptr<float>()),
        tinyply::Type::INVALID, 0);

    // opacities
    result_file.add_properties_to_element(
        "vertex", {"opacity"},
        tinyply::Type::FLOAT32, opacities.size(0),
        reinterpret_cast<uint8_t*>(opacities.data_ptr<float>()),
        tinyply::Type::INVALID, 0);

    // scale
    std::size_t n_scale = scale.size(1);
    std::vector<std::string> property_names_scale(n_scale);
    for (int i = 0; i < n_scale; ++i)
        property_names_scale[i] = "scale_" + std::to_string(i);

    result_file.add_properties_to_element(
        "vertex", property_names_scale,
        tinyply::Type::FLOAT32, scale.size(0),
        reinterpret_cast<uint8_t*>(scale.data_ptr<float>()),
        tinyply::Type::INVALID, 0);

    // rotation
    std::size_t n_rotation = rotation.size(1);
    std::vector<std::string> property_names_rotation(n_rotation);
    for (int i = 0; i < n_rotation; ++i)
        property_names_rotation[i] = "rot_" + std::to_string(i);

    result_file.add_properties_to_element(
        "vertex", property_names_rotation,
        tinyply::Type::FLOAT32, rotation.size(0),
        reinterpret_cast<uint8_t*>(rotation.data_ptr<float>()),
        tinyply::Type::INVALID, 0);

    // Write the file
    result_file.write(outstream_binary, true);

    fb_binary.close();
}

void GaussianModel::trainingSetup()
{
    this->sparse_optimizer_.reset(new SparseGaussianAdam(Tensor_vec_xyz_, 0.0, 1e-15));
    sparse_optimizer_->param_groups()[0].options().set_lr(position_lr_);

    sparse_optimizer_->add_param_group(Tensor_vec_feature_dc_);
    sparse_optimizer_->param_groups()[1].options().set_lr(feature_lr_);

    sparse_optimizer_->add_param_group(Tensor_vec_feature_rest_);
    sparse_optimizer_->param_groups()[2].options().set_lr(feature_lr_ / 20.0);

    sparse_optimizer_->add_param_group(Tensor_vec_opacity_);
    sparse_optimizer_->param_groups()[3].options().set_lr(opacity_lr_);

    sparse_optimizer_->add_param_group(Tensor_vec_scaling_);
    sparse_optimizer_->param_groups()[4].options().set_lr(scaling_lr_);

    sparse_optimizer_->add_param_group(Tensor_vec_rotation_);
    sparse_optimizer_->param_groups()[5].options().set_lr(rotation_lr_);

    if (apply_exposure_)
    {
        this->exposure_optimizer_.reset(new torch::optim::Adam(Tensor_vec_exposure_, {}));
        exposure_optimizer_->param_groups()[0].options().set_lr(exposure_lr_);
    }
}

void GaussianModel::densificationPostfix(
    torch::Tensor& new_xyz,
    torch::Tensor& new_features_dc,
    torch::Tensor& new_features_rest,
    torch::Tensor& new_opacities,
    torch::Tensor& new_scaling,
    torch::Tensor& new_rotation)
{
    std::vector<torch::Tensor> optimizable_tensors(6);
    std::vector<torch::Tensor> tensors_dict = 
    {
        new_xyz,
        new_features_dc,
        new_features_rest,
        new_opacities,
        new_scaling,
        new_rotation
    };
    auto& param_groups = this->sparse_optimizer_->param_groups();
    auto& optimizer_state = this->sparse_optimizer_->get_state();

    for (int group_idx = 0; group_idx < 6; ++group_idx) 
    {
        auto& group = param_groups[group_idx];
        assert(group.params().size() == 1);
        auto& extension_tensor = tensors_dict[group_idx];
        auto& param = group.params()[0];

        auto old_param_impl = param.unsafeGetTensorImpl();

        param = torch::cat({param, extension_tensor}, /*dim=*/0).requires_grad_();
        // if (group_idx == 0) param = torch::cat({param, extension_tensor}, /*dim=*/0).requires_grad_(false);  // fix xyz
        // else param = torch::cat({param, extension_tensor}, /*dim=*/0).requires_grad_();  // fix xyz
        group.params()[0] = param;

        auto new_param_impl = param.unsafeGetTensorImpl();

        auto state_it = optimizer_state.find(old_param_impl);
        if (state_it != optimizer_state.end()) 
        {
            auto stored_state = state_it->second;

            stored_state.exp_avg = torch::cat({stored_state.exp_avg.clone(), torch::zeros_like(extension_tensor)}, /*dim=*/0);
            stored_state.exp_avg_sq = torch::cat({stored_state.exp_avg_sq.clone(), torch::zeros_like(extension_tensor)}, /*dim=*/0);

            optimizer_state.erase(state_it);

            optimizer_state[new_param_impl] = stored_state;
        }
        else 
        {
            State new_state;
            new_state.step = 0;
            new_state.exp_avg = torch::zeros_like(param, torch::MemoryFormat::Preserve);
            new_state.exp_avg_sq = torch::zeros_like(param, torch::MemoryFormat::Preserve);
            new_state.initialized = true;

            optimizer_state[new_param_impl] = new_state;
        }

        optimizable_tensors[group_idx] = param;
    }

    this->xyz_ = optimizable_tensors[0];
    this->features_dc_ = optimizable_tensors[1];
    this->features_rest_ = optimizable_tensors[2];
    this->opacity_ = optimizable_tensors[3];
    this->scaling_ = optimizable_tensors[4];
    this->rotation_ = optimizable_tensors[5];

    GAUSSIAN_MODEL_TENSORS_TO_VEC
}

void extend(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc)
{
    torch::NoGradGuard no_grad;
    torch::Tensor bg;
    if (pc->white_background_) bg = torch::ones({3}, torch::kFloat32).cuda();
    else bg = torch::zeros({3}, torch::kFloat32).cuda();
    std::shared_ptr<Camera> viewpoint_cam = dataset->train_cameras_.back();
    auto render_pkg = render(viewpoint_cam, pc, bg, pc->apply_exposure_, true);
    auto rendered_alpha = 1 - std::get<2>(render_pkg).squeeze(0);

    int n = dataset->pointcloud_.size();
    assert(dataset->pointsource_.size() == dataset->pointcloud_.size());
    assert(dataset->pointweight_.size() == dataset->pointcloud_.size());
    std::vector<float> float_point(n * 3);
    std::vector<float> float_color(n * 3);
    for (size_t i = 0; i < n; ++i) 
    {
        float_point[3 * i + 0] = static_cast<float>(dataset->pointcloud_[i][0]);
        float_point[3 * i + 1] = static_cast<float>(dataset->pointcloud_[i][1]);
        float_point[3 * i + 2] = static_cast<float>(dataset->pointcloud_[i][2]);
        float_color[3 * i + 0] = static_cast<float>(dataset->pointcolor_[i][0]);
        float_color[3 * i + 1] = static_cast<float>(dataset->pointcolor_[i][1]);
        float_color[3 * i + 2] = static_cast<float>(dataset->pointcolor_[i][2]);
    }
    torch::Tensor points = torch::from_blob(float_point.data(), {n, 3}).to(torch::kFloat32).cuda();
    torch::Tensor colors = torch::from_blob(float_color.data(), {n, 3}).to(torch::kFloat32).cuda();
    torch::Tensor depths_in_rsp_frame = torch::from_blob(dataset->pointdepth_.data(), {n}).to(torch::kFloat32).cuda();
    torch::Tensor point_sources = torch::from_blob(dataset->pointsource_.data(), {n}, torch::kUInt8).to(torch::kCUDA);
    torch::Tensor point_weights = torch::from_blob(dataset->pointweight_.data(), {n}).to(torch::kFloat32).cuda();

    /// filter
    auto R_wc = dataset->R_wc_.back();
    auto t_wc = dataset->t_wc_.back();
    auto R_cw = R_wc.transpose();
    auto t_cw = - R_cw * t_wc;
    std::vector<float> float_R_cw(3 * 3);
    std::vector<float> float_t_cw(3);
    for (size_t i = 0; i < 3; ++i)
    {
        float_R_cw[3 * i + 0] = static_cast<float>(R_cw(i, 0));
        float_R_cw[3 * i + 1] = static_cast<float>(R_cw(i, 1));
        float_R_cw[3 * i + 2] = static_cast<float>(R_cw(i, 2));
        float_t_cw[i] = static_cast<float>(t_cw[i]);
    }
    torch::Tensor R_cw_tensor = torch::from_blob(float_R_cw.data(), {3, 3}).to(torch::kFloat32).cuda();
    torch::Tensor t_cw_tensor = torch::from_blob(float_t_cw.data(), {3, 1}).to(torch::kFloat32).cuda();
    auto points_camera = torch::matmul(points, R_cw_tensor.t()) + t_cw_tensor.view({1, 3});  // (n, 3)
    auto depths = points_camera.index({torch::indexing::Slice(), 2});  // (n)
    float fx = static_cast<float>(viewpoint_cam->fx_);
    float fy = static_cast<float>(viewpoint_cam->fy_);
    float cx = static_cast<float>(viewpoint_cam->cx_);
    float cy = static_cast<float>(viewpoint_cam->cy_);
    float focal = (fx + fy) / 2.0;
    torch::Tensor x_pixel = (points_camera.index({torch::indexing::Slice(), 0}) * fx) / depths + cx;
    torch::Tensor y_pixel = (points_camera.index({torch::indexing::Slice(), 1}) * fy) / depths + cy;
    auto pixels = torch::stack({x_pixel, y_pixel}, 1);  // (n, 2)
    pixels = pixels.floor().to(torch::kInt32);

    auto pixels_float = pixels.to(torch::kFloat32);
    auto pixels_with_depth = torch::cat({pixels_float, depths.unsqueeze(1)}, 1).to(torch::kCPU);
    auto pixels_depth_a = pixels_with_depth.accessor<float, 2>();

    std::unordered_map<std::string, std::pair<int, float>> pixel_depth_map;
    for (int i = 0; i < pixels_with_depth.size(0); ++i) {
        int x = static_cast<int>(pixels_depth_a[i][0]);
        int y = static_cast<int>(pixels_depth_a[i][1]);
        float depth = pixels_depth_a[i][2];
        
        std::string key = std::to_string(x) + "_" + std::to_string(y);
        if (!pixel_depth_map.count(key) || depth < pixel_depth_map[key].second) {
            pixel_depth_map[key] = {i, depth};
        }
    }

    std::vector<int64_t> keep_indices;
    for (const auto& item : pixel_depth_map) {
        keep_indices.push_back(item.second.first);
    }

    auto keep_indices_tensor = torch::from_blob(
        keep_indices.data(), 
        {static_cast<int64_t>(keep_indices.size())}, 
        torch::kInt64
    ).to(points.device());
    auto filtered_points = points.index_select(0, keep_indices_tensor);
    auto filtered_colors = colors.index_select(0, keep_indices_tensor);
    auto filtered_depths_in_rsp_frame = depths_in_rsp_frame.index_select(0, keep_indices_tensor);
    auto filtered_pixels = pixels.index_select(0, keep_indices_tensor);
    auto filtered_sources = point_sources.index_select(0, keep_indices_tensor);
    auto filtered_weights = point_weights.index_select(0, keep_indices_tensor);

    int H = viewpoint_cam->image_height_, W = viewpoint_cam->image_width_;
    auto filter = [H, W, &rendered_alpha](const torch::Tensor& points, 
                                        const torch::Tensor& colors, 
                                        const torch::Tensor& depths_in_rsp_frame, 
                                        const torch::Tensor& pixels,
                                        const torch::Tensor& sources,
                                        const torch::Tensor& weights)
    {
        auto in_image = (pixels.index({torch::indexing::Slice(), 0}) >= 0) & 
                        (pixels.index({torch::indexing::Slice(), 0}) < W) &
                        (pixels.index({torch::indexing::Slice(), 1}) >= 0) & 
                        (pixels.index({torch::indexing::Slice(), 1}) < H);  // (n) bool
        
        auto positive_depth = depths_in_rsp_frame > 0;

        auto x_coords = pixels.index({torch::indexing::Slice(), 0}).clamp(0, W - 1);
        auto y_coords = pixels.index({torch::indexing::Slice(), 1}).clamp(0, H - 1);
        auto opaque = rendered_alpha.index({y_coords, x_coords}) < 0.99;  // (n) bool

        auto valid_flag = torch::logical_and(torch::logical_and(in_image, positive_depth), opaque);
        auto filtered_points = points.index({valid_flag, torch::indexing::Slice()});
        auto filtered_colors = colors.index({valid_flag, torch::indexing::Slice()});
        auto filtered_depths = depths_in_rsp_frame.index({valid_flag});
        auto filtered_sources = sources.index({valid_flag});
        auto filtered_weights = weights.index({valid_flag});
        return std::make_tuple(filtered_points, filtered_colors, filtered_depths, filtered_sources, filtered_weights);
    };

    // auto filtered_pkg = filter(points, colors, depths_in_rsp_frame, pixels);
    auto filtered_pkg = filter(filtered_points, filtered_colors, filtered_depths_in_rsp_frame, filtered_pixels, filtered_sources, filtered_weights);
    
    /// densification
    torch::Tensor fused_point_cloud = std::get<0>(filtered_pkg);  // (n, 3)
    torch::Tensor fused_color = RGB2SH(std::get<1>(filtered_pkg));
    torch::Tensor fused_sources = std::get<3>(filtered_pkg);
    torch::Tensor fused_weights = std::get<4>(filtered_pkg);

    uint64_t inserted_from_lidar = fused_sources.eq(POINT_SOURCE_LIDAR).sum().item<int64_t>();
    uint64_t inserted_from_depth = fused_sources.eq(POINT_SOURCE_DEPTH_COMPLETION).sum().item<int64_t>();
    pc->inserted_from_lidar_ += inserted_from_lidar;
    pc->inserted_from_depth_completion_ += inserted_from_depth;
    int num = fused_point_cloud.size(0);
    int deg_2 = (pc->sh_degree_ + 1) * (pc->sh_degree_ + 1);
    torch::Tensor features = torch::zeros({num, 3, deg_2}, torch::kFloat32).cuda();  // (n, 3, 16)
    features.index({torch::indexing::Slice(), torch::indexing::Slice(0, 3), 0}) = fused_color;
    torch::Tensor features_dc = features.index({torch::indexing::Slice(),
                          torch::indexing::Slice(),
                          torch::indexing::Slice(0, 1)}).transpose(1, 2).contiguous();  // (n, 1, 3)
    torch::Tensor features_rest = features.index({torch::indexing::Slice(),
                          torch::indexing::Slice(),
                          torch::indexing::Slice(1, features.size(2))}).transpose(1, 2).contiguous();  // (n, 15, 3)
    torch::Tensor depth_term = pc->scaling_scale_ * std::get<2>(filtered_pkg) / focal;
    torch::Tensor scales;
    if (dataset->enable_detail_weight_scaling_) {
        torch::Tensor weights_clamped = torch::clamp(fused_weights, 0.0f, 1.0f);
        torch::Tensor detail_mult = dataset->detail_weight_scale_min_ +
                                    torch::pow(1.0f - weights_clamped, dataset->detail_weight_scale_gamma_) *
                                    (dataset->detail_weight_scale_max_ - dataset->detail_weight_scale_min_);
        torch::Tensor flat_mask = weights_clamped < kFlatDetailThreshold;
        torch::Tensor flat_mult = torch::full_like(detail_mult, kFlatScaleMultiplier);
        detail_mult = torch::where(flat_mask, torch::maximum(detail_mult, flat_mult), detail_mult);
        scales = torch::log(torch::clamp_min(depth_term * detail_mult, 1e-8f)).unsqueeze(1).repeat({1, 3});
    } else {
        scales = torch::log(torch::clamp_min(depth_term, 1e-8f)).unsqueeze(1).repeat({1, 3});
    }  // (n, 3)
    torch::Tensor rots = torch::zeros({num, 4}, torch::kFloat32).cuda();  // (n, 4)
    rots.index({torch::indexing::Slice(), 0}) = 1;
    torch::Tensor opacities = general_utils::inverse_sigmoid(0.1f * torch::ones({num, 1}, torch::kFloat32).cuda());  // (n, 1)

    pc->densificationPostfix(fused_point_cloud, features_dc, features_rest, opacities, scales, rots);

    std::cout << std::fixed << std::setprecision(2) 
              << "\033[1;32m Insert " << double(fused_point_cloud.size(0)) / 1000 
              << "k GS" << ",\033[0m"
              << " [LiDAR: " << inserted_from_lidar
              << ", Depth: " << inserted_from_depth << "]";

    // Hole filling: lightweight sparse pass to preserve real-time speed.
    if (dataset->enable_weighted_sampling_ && dataset->enable_hole_filling_)
    {
        const auto& cam = dataset->train_cameras_.back();
        if (cam->original_depth_.numel() > 0 && cam->original_image_.numel() > 0)
        {
            torch::Tensor alpha_2d = rendered_alpha;
            if (alpha_2d.dim() == 3) alpha_2d = alpha_2d.squeeze(0);
            alpha_2d = alpha_2d.to(torch::kCPU).contiguous();

            torch::Tensor depth_2d = cam->original_depth_.to(torch::kCPU).contiguous();
            if (depth_2d.dim() == 3) depth_2d = depth_2d.squeeze(0);

            torch::Tensor image_3c = cam->original_image_.to(torch::kCPU).contiguous();
            if (image_3c.dim() != 3 || image_3c.size(0) != 3)
            {
                image_3c = torch::zeros({3, cam->image_height_, cam->image_width_}, torch::kFloat32);
            }

            const int H = cam->image_height_;
            const int W = cam->image_width_;
            const int grid_step = 10;
            const int min_hole_gaussians = 96;
            const int max_hole_gaussians = std::max(min_hole_gaussians, static_cast<int>(fused_point_cloud.size(0) * 0.6));

            auto alpha_acc = alpha_2d.accessor<float, 2>();
            auto depth_acc = depth_2d.accessor<float, 2>();
            auto image_acc = image_3c.accessor<float, 3>();

            std::vector<float> hole_xyz;
            std::vector<float> hole_rgb;
            std::vector<float> hole_scales;
            hole_xyz.reserve(max_hole_gaussians * 3);
            hole_rgb.reserve(max_hole_gaussians * 3);
            hole_scales.reserve(max_hole_gaussians);

            for (int y = 1; y < H - 1 && static_cast<int>(hole_scales.size()) < max_hole_gaussians; y += grid_step)
            {
                for (int x = 1; x < W - 1 && static_cast<int>(hole_scales.size()) < max_hole_gaussians; x += grid_step)
                {
                    if (y >= alpha_2d.size(0) || x >= alpha_2d.size(1)) continue;
                    if (alpha_acc[y][x] >= dataset->hole_alpha_threshold_) continue;

                    float d = depth_acc[y][x];
                    if (d <= 0.0f || d > dataset->max_depth_) continue;

                    // Fast coplanarity proxy: local 4-neighbor depth variation.
                    float dvar = 0.25f * (
                        std::abs(d - depth_acc[y - 1][x]) +
                        std::abs(d - depth_acc[y + 1][x]) +
                        std::abs(d - depth_acc[y][x - 1]) +
                        std::abs(d - depth_acc[y][x + 1]));
                    if (dvar > static_cast<float>(dataset->hole_depth_variance_threshold_ * 2.0)) continue;

                    // Fast texture proxy: local RGB variation (skip detailed regions).
                    auto color_diff = [&](int yy, int xx) {
                        float dr = std::abs(image_acc[0][y][x] - image_acc[0][yy][xx]);
                        float dg = std::abs(image_acc[1][y][x] - image_acc[1][yy][xx]);
                        float db = std::abs(image_acc[2][y][x] - image_acc[2][yy][xx]);
                        return (dr + dg + db) / 3.0f;
                    };
                    float cvar = 0.25f * (
                        color_diff(y - 1, x) +
                        color_diff(y + 1, x) +
                        color_diff(y, x - 1) +
                        color_diff(y, x + 1));
                    if (cvar > static_cast<float>(dataset->hole_color_variance_threshold_ * 1.5)) continue;

                    float x_cam = (x - cam->cx_) * d / cam->fx_;
                    float y_cam = (y - cam->cy_) * d / cam->fy_;
                    Eigen::Vector3d pt_cam(x_cam, y_cam, d);
                    Eigen::Vector3d pt_world = dataset->R_wc_.back() * pt_cam + dataset->t_wc_.back();

                    hole_xyz.push_back(static_cast<float>(pt_world.x()));
                    hole_xyz.push_back(static_cast<float>(pt_world.y()));
                    hole_xyz.push_back(static_cast<float>(pt_world.z()));

                    hole_rgb.push_back(image_acc[0][y][x]);
                    hole_rgb.push_back(image_acc[1][y][x]);
                    hole_rgb.push_back(image_acc[2][y][x]);

                    float scaled_depth = d * static_cast<float>(dataset->hole_scale_multiplier_);
                    float init_scale = static_cast<float>(pc->scaling_scale_) * scaled_depth / cam->fx_;
                    hole_scales.push_back(std::log(std::max(init_scale, 1e-8f)));
                }
            }

            if (!hole_scales.empty())
            {
                const int n_holes = static_cast<int>(hole_scales.size());
                torch::Tensor hole_cloud = torch::from_blob(hole_xyz.data(), {n_holes, 3}, torch::kFloat32).clone().to(torch::kCUDA);
                torch::Tensor hole_colors_tensor = torch::from_blob(hole_rgb.data(), {n_holes, 3}, torch::kFloat32).clone().to(torch::kCUDA);
                torch::Tensor hole_scales_init = torch::from_blob(hole_scales.data(), {n_holes}, torch::kFloat32).clone().to(torch::kCUDA);

                // Match the regular extend() feature initialization path.
                torch::Tensor hole_features = torch::zeros({n_holes, 3, deg_2}, torch::kFloat32).cuda();
                hole_features.index({torch::indexing::Slice(), torch::indexing::Slice(0, 3), 0}) = RGB2SH(hole_colors_tensor);
                torch::Tensor hole_features_dc = hole_features.index({torch::indexing::Slice(),
                                                                       torch::indexing::Slice(),
                                                                       torch::indexing::Slice(0, 1)}).transpose(1, 2).contiguous();
                torch::Tensor hole_features_rest = hole_features.index({torch::indexing::Slice(),
                                                                         torch::indexing::Slice(),
                                                                         torch::indexing::Slice(1, hole_features.size(2))}).transpose(1, 2).contiguous();
                torch::Tensor hole_scales_tensor = hole_scales_init.unsqueeze(1).repeat({1, 3});
                torch::Tensor hole_rots = torch::zeros({n_holes, 4}, torch::kFloat32).cuda();
                hole_rots.index({torch::indexing::Slice(), 0}) = 1;
                torch::Tensor hole_opacities = general_utils::inverse_sigmoid(0.2f * torch::ones({n_holes, 1}, torch::kFloat32).cuda());

                pc->densificationPostfix(hole_cloud, hole_features_dc, hole_features_rest, hole_opacities, hole_scales_tensor, hole_rots);
                std::cout << "\033[1;33m [Hole Filling: " << n_holes
                          << ", grid=" << grid_step
                          << ", cap=" << max_hole_gaussians << "]\033[0m";
            }
        }
    }

    dataset->pointcloud_.clear();
    dataset->pointcolor_.clear();
    dataset->pointdepth_.clear();
    dataset->pointsource_.clear();
    dataset->pointweight_.clear();
}

void decayOptList(int max_iters, const int train_camera_num, 
                  const std::shared_ptr<Dataset>& dataset, const std::vector<int>& all_list, std::vector<int>& opt_list)
{
    Eigen::Vector3d t0 = dataset->t_wc_[0];
    double dist = (dataset->t_wc_.back() - t0).norm();
    if (dist > 120)
    {
        max_iters /= 2;
        opt_list.clear();
        std::random_device rd;
        std::mt19937 gen(rd());
        int split = train_camera_num * 2 / 3;
        int half = max_iters / 2;
        std::sample(all_list.begin(), all_list.begin() + split,
                    std::back_inserter(opt_list), std::min(half, split), gen);
        std::sample(all_list.begin() + split, all_list.end(),
                    std::back_inserter(opt_list), std::min(half, train_camera_num - split), gen);
    }
}

double optimize(const std::shared_ptr<Dataset>& dataset, std::shared_ptr<GaussianModel>& pc)
{
    pc->t_start_ = std::chrono::steady_clock::now();
    int updated_num = 0;
    std::vector<int> opt_list;
    int max_iters = 100;

    int train_camera_num = dataset->train_cameras_.size();
    std::vector<int> all_list(train_camera_num);
    std::iota(all_list.begin(), all_list.end(), 0);

    std::random_device rd;
    std::mt19937 gen(rd());
    if (train_camera_num <= max_iters) 
    {
        opt_list = all_list;
    }
    else
    {
        std::sample(all_list.begin(), all_list.end(), 
                    std::back_inserter(opt_list), max_iters, gen);
    } 
    if (pc->iteration_decay_) decayOptList(max_iters, train_camera_num, dataset, all_list, opt_list);
    std::shuffle(opt_list.begin(), opt_list.end(), gen);
    torch::cuda::synchronize();
    pc->t_end_ = std::chrono::steady_clock::now();
    pc->t_optlist_ += std::chrono::duration_cast<std::chrono::duration<double>>(pc->t_end_ - pc->t_start_).count();

    pc->t_start_ = std::chrono::steady_clock::now();
    torch::Tensor bg;
    if (pc->white_background_) bg = torch::ones({3}, torch::kFloat32).cuda();
    else bg = torch::zeros({3}, torch::kFloat32).cuda();
    torch::cuda::synchronize();
    pc->t_end_ = std::chrono::steady_clock::now();
    pc->t_tocuda_ += std::chrono::duration_cast<std::chrono::duration<double>>(pc->t_end_ - pc->t_start_).count();
    for (int idx : opt_list)
    {
        pc->t_start_ = std::chrono::steady_clock::now();
        const std::shared_ptr<Camera>& viewpoint_cam = dataset->train_cameras_[idx];
        auto gt_image = viewpoint_cam->original_image_.to(torch::kCUDA, /*non_blocking=*/true);
        auto gt_depth = viewpoint_cam->original_depth_.to(torch::kCUDA, /*non_blocking=*/true);
        torch::cuda::synchronize();
        pc->t_end_ = std::chrono::steady_clock::now();
        pc->t_tocuda_ += std::chrono::duration_cast<std::chrono::duration<double>>(pc->t_end_ - pc->t_start_).count();
        pc->t_start_ = std::chrono::steady_clock::now();
        auto render_pkg = render(viewpoint_cam, pc, bg, pc->apply_exposure_);
        auto rendered_image = std::get<0>(render_pkg);
        auto rendered_depth = std::get<1>(render_pkg);
        auto mask = (gt_depth > 0) & (rendered_depth > 0);
        auto Ll1 = loss_utils::l1_loss(rendered_image, gt_image);
        auto Ll1_depth = torch::abs(rendered_depth.masked_select(mask) - gt_depth.masked_select(mask)).mean();
        float lambda_dssim = pc->lambda_dssim_;
        float lambda_depth = pc->lambda_depth_;
        torch::Tensor ssim_value;
        torch::Tensor rendered_image_unsq = rendered_image.unsqueeze(0);
        torch::Tensor gt_image_unsq = gt_image.unsqueeze(0);
        ssim_value = loss_utils::fused_ssim(rendered_image_unsq, gt_image_unsq);
        auto loss = (1.0 - lambda_dssim) * Ll1 + lambda_dssim * (1.0 - ssim_value);
        if (pc->optimize_depth_) loss += lambda_depth * Ll1_depth;
        torch::cuda::synchronize();
        pc->t_end_ = std::chrono::steady_clock::now();
        pc->t_forward_ += std::chrono::duration_cast<std::chrono::duration<double>>(pc->t_end_ - pc->t_start_).count();
        
        pc->t_start_ = std::chrono::steady_clock::now();
        loss.backward();
        torch::cuda::synchronize();
        pc->t_end_ = std::chrono::steady_clock::now();
        pc->t_backward_ += std::chrono::duration_cast<std::chrono::duration<double>>(pc->t_end_ - pc->t_start_).count();

        pc->t_start_ = std::chrono::steady_clock::now();
        auto visible = std::get<4>(render_pkg);
        updated_num += visible.sum().item<int>();
        pc->sparse_optimizer_->set_visibility_and_N(visible, pc->getXYZ().size(0));
        pc->sparse_optimizer_->step();
        pc->sparse_optimizer_->zero_grad(true);
        if (pc->apply_exposure_)
        {
            pc->exposure_optimizer_->step();
            pc->exposure_optimizer_->zero_grad(true);
        }
        torch::cuda::synchronize();
        pc->t_end_ = std::chrono::steady_clock::now();
        pc->t_step_ += std::chrono::duration_cast<std::chrono::duration<double>>(pc->t_end_ - pc->t_start_).count();
    }

    return updated_num / opt_list.size();
}

EvalMetrics evaluateVisualQuality(const std::shared_ptr<Dataset>& dataset,
                                  std::shared_ptr<GaussianModel>& pc,
                                  const std::string& result_path,
                                  const std::string& lpips_path)
{
    EvalMetrics metrics;

    std::cout << "\n     🎉 Evaluate Visual Quality 🎉\n";
    std::cout << "\n        [Number of Final Gaussians] " << pc->getXYZ().size(0) << std::endl;
    fs::create_directories(result_path);

    std::string render_dir_path = result_path + "/render";
    fs::create_directories(render_dir_path);
    std::string render_depth_dir_path = result_path + "/render_depth";
    fs::create_directories(render_depth_dir_path);
    std::string gt_dir_path = result_path + "/gt";
    fs::create_directories(gt_dir_path);

    torch::Tensor bg;
    if (pc->white_background_) bg = torch::ones({3}, torch::kFloat32).cuda();
    else bg = torch::zeros({3}, torch::kFloat32).cuda();
    torch::jit::script::Module m_lpips;
    try 
    {
        m_lpips = torch::jit::load(lpips_path + "/lpips_alex.pt");
        m_lpips.to(torch::kCUDA);
    }
    catch (const c10::Error& e) 
    {
        std::cerr << "lpips model loading failed: " << e.what() << std::endl;
    }

    {
        double psnrs = 0;
        double ssims = 0;
        double lpipss = 0;
        for (const auto& train_camera : dataset->train_cameras_)
        {
            auto render_pkg = render(train_camera, pc, bg, pc->apply_exposure_);
            auto rendered_image = std::get<0>(render_pkg).clamp(0, 1);
            auto rendered_depth = std::get<1>(render_pkg);
            auto gt_image = train_camera->original_image_.cuda().clamp(0, 1);
            double psnr = loss_utils::psnr(rendered_image, gt_image).mean().item<double>();
            double ssim = loss_utils::ssim(rendered_image, gt_image).item<double>();
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(rendered_image.unsqueeze(0));
            inputs.push_back(gt_image.unsqueeze(0));
            double lpips = m_lpips.forward(inputs).toTensor().item<double>();
            psnrs += psnr;
            ssims += ssim;
            lpipss += lpips;

            int H = rendered_image.size(1), W = rendered_image.size(2);

            torch::Tensor a_cpu = rendered_image.to(torch::kCPU).permute({1, 2, 0}).contiguous();
            a_cpu = a_cpu.mul(255).clamp(0, 255).to(torch::kU8);
            cv::Mat a_img(H, W, CV_8UC3, a_cpu.data_ptr<uint8_t>());
            cv::cvtColor(a_img, a_img, cv::COLOR_RGB2BGR);
            cv::imwrite(render_dir_path + "/" + train_camera->image_name_, a_img);

            torch::Tensor b_cpu = gt_image.to(torch::kCPU).permute({1, 2, 0}).contiguous();
            b_cpu = b_cpu.mul(255).clamp(0, 255).to(torch::kU8);
            cv::Mat b_img(H, W, CV_8UC3, b_cpu.data_ptr<uint8_t>());
            cv::cvtColor(b_img, b_img, cv::COLOR_RGB2BGR);
            cv::imwrite(gt_dir_path + "/" + train_camera->image_name_, b_img);

            torch::Tensor depth_map_normalized = (rendered_depth - rendered_depth.min()) / 
                                                     (rendered_depth.max() - rendered_depth.min()) * 255;
            torch::Tensor c_cpu = depth_map_normalized.to(torch::kCPU);
            cv::Mat c_img(H, W, CV_32FC1, c_cpu.data_ptr<float>());
            c_img.convertTo(c_img, CV_8UC1);
            cv::applyColorMap(c_img, c_img, cv::COLORMAP_JET);
            cv::imwrite(render_depth_dir_path + "/" + train_camera->image_name_, c_img);
        }
        psnrs /= dataset->train_cameras_.size();
        ssims /= dataset->train_cameras_.size();
        lpipss /= dataset->train_cameras_.size();
        metrics.train_psnr = psnrs;
        metrics.train_ssim = ssims;
        metrics.train_lpips = lpipss;
        std::cout << std::fixed << std::setprecision(2) << "        [Training View PSNR] " << psnrs << std::endl;
        std::cout << std::fixed << std::setprecision(3) << "        [Training View SSIM] " << ssims << std::endl;
        std::cout << std::fixed << std::setprecision(3) << "        [Training View LPIPS] " << lpipss << std::endl;
    }
    {
        double psnrs = 0;
        double ssims = 0;
        double lpipss = 0;
        for (const auto& test_camera : dataset->test_cameras_)
        {
            auto render_pkg = render(test_camera, pc, bg, pc->apply_exposure_);
            auto rendered_image = std::get<0>(render_pkg).clamp(0, 1);
            auto rendered_depth = std::get<1>(render_pkg);
            auto gt_image = test_camera->original_image_.cuda().clamp(0, 1);
            double psnr = loss_utils::psnr(rendered_image, gt_image).mean().item<double>();
            double ssim = loss_utils::ssim(rendered_image, gt_image).item<double>();
            std::vector<torch::jit::IValue> inputs;
            inputs.push_back(rendered_image.unsqueeze(0));
            inputs.push_back(gt_image.unsqueeze(0));
            double lpips = m_lpips.forward(inputs).toTensor().item<double>();
            psnrs += psnr;
            ssims += ssim;
            lpipss += lpips;

            int H = rendered_image.size(1), W = rendered_image.size(2);

            torch::Tensor a_cpu = rendered_image.to(torch::kCPU).permute({1, 2, 0}).contiguous();
            a_cpu = a_cpu.mul(255).clamp(0, 255).to(torch::kU8);
            cv::Mat a_img(H, W, CV_8UC3, a_cpu.data_ptr<uint8_t>());
            cv::cvtColor(a_img, a_img, cv::COLOR_RGB2BGR);
            cv::imwrite(render_dir_path + "/" + test_camera->image_name_, a_img);

            torch::Tensor b_cpu = gt_image.to(torch::kCPU).permute({1, 2, 0}).contiguous();
            b_cpu = b_cpu.mul(255).clamp(0, 255).to(torch::kU8);
            cv::Mat b_img(H, W, CV_8UC3, b_cpu.data_ptr<uint8_t>());
            cv::cvtColor(b_img, b_img, cv::COLOR_RGB2BGR);
            cv::imwrite(gt_dir_path + "/" + test_camera->image_name_, b_img);

            torch::Tensor depth_map_normalized = (rendered_depth - rendered_depth.min()) / 
                                                     (rendered_depth.max() - rendered_depth.min()) * 255;
            torch::Tensor c_cpu = depth_map_normalized.to(torch::kCPU);
            cv::Mat c_img(H, W, CV_32FC1, c_cpu.data_ptr<float>());
            c_img.convertTo(c_img, CV_8UC1);
            cv::applyColorMap(c_img, c_img, cv::COLORMAP_JET);
            cv::imwrite(render_depth_dir_path + "/" + test_camera->image_name_, c_img);
        }
        psnrs /= dataset->test_cameras_.size();
        ssims /= dataset->test_cameras_.size();
        lpipss /= dataset->test_cameras_.size();
        metrics.novel_psnr = psnrs;
        metrics.novel_ssim = ssims;
        metrics.novel_lpips = lpipss;
        std::cout << std::fixed << std::setprecision(2) << "        [In-Sequence Novel View PSNR] " << psnrs << std::endl;
        std::cout << std::fixed << std::setprecision(3) << "        [In-Sequence Novel View SSIM] " << ssims << std::endl;
        std::cout << std::fixed << std::setprecision(3) << "        [In-Sequence Novel View LPIPS] " << lpipss << std::endl;
    }

    return metrics;
}