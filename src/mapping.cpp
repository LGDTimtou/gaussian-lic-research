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

#include "mapping.h"
#include "gaussian.h"

#include <atomic>
#include <thread>
#include <condition_variable>
#include <atomic>
#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <cstring>
#include <termios.h>
#include <unistd.h>
#include <fcntl.h>

namespace fs = std::filesystem;

namespace {

std::string makeTimestampString()
{
    auto now = std::chrono::system_clock::now();
    std::time_t now_c = std::chrono::system_clock::to_time_t(now);
    std::tm tm_now = *std::localtime(&now_c);
    std::ostringstream oss;
    oss << std::put_time(&tm_now, "%Y%m%d_%H%M%S");
    return oss.str();
}

std::string joinPath(const std::string& a, const std::string& b)
{
    return (fs::path(a) / fs::path(b)).string();
}

void writeRunInfoJson(const std::string& json_path,
                      const std::string& result_root,
                      const std::string& run_folder,
                      const std::string& run_folder_name,
                      const Params& prm,
                      double total_mapping_time,
                      double total_adding_time,
                      double total_extending_time,
                      const std::shared_ptr<Dataset>& dataset,
                      const std::shared_ptr<GaussianModel>& gaussians,
                      const EvalMetrics& eval_metrics)
{
    std::ofstream ofs(json_path);
    if (!ofs.is_open())
    {
        std::cerr << "Failed to open run info output path: " << json_path << std::endl;
        return;
    }

    ofs << std::fixed;
    ofs << "{\n";
    ofs << "  \"paths\": {\n";
    ofs << "    \"result_root\": \"" << result_root << "\",\n";
    ofs << "    \"run_folder\": \"" << run_folder << "\",\n";
    ofs << "    \"run_folder_name\": \"" << run_folder_name << "\"\n";
    ofs << "  },\n";
    ofs << "  \"parameters\": {\n";
    ofs << "    \"depth_completion\": " << (prm.depth_completion ? "true" : "false") << ",\n";
    ofs << "    \"patch_size\": " << prm.patch_size << ",\n";
    ofs << "    \"max_depth\": " << std::setprecision(6) << prm.max_depth << ",\n";
    ofs << "    \"select_every_k_frame\": " << prm.select_every_k_frame << ",\n";
    ofs << "    \"max_keyframes_handled\": " << prm.max_keyframes_handled << ",\n";
    ofs << "    \"rgb_edge_canny_low\": " << std::setprecision(6) << prm.rgb_edge_canny_low << ",\n";
    ofs << "    \"rgb_edge_canny_high\": " << std::setprecision(6) << prm.rgb_edge_canny_high << ",\n";
    ofs << "    \"depth_edge_canny_low\": " << std::setprecision(6) << prm.depth_edge_canny_low << ",\n";
    ofs << "    \"depth_edge_canny_high\": " << std::setprecision(6) << prm.depth_edge_canny_high << ",\n";
    ofs << "    \"rgb_only_edge_map\": " << (prm.rgb_only_edge_map ? "true" : "false") << ",\n";
    ofs << "    \"disable_file_writes\": " << (prm.disable_file_writes ? "true" : "false") << ",\n";
    ofs << "    \"dataset_name\": \"" << prm.dataset_name << "\",\n";
    ofs << "    \"dataset_bag_path\": \"" << prm.dataset_bag_path << "\",\n";
    ofs << "    \"tree_max_leaves\": " << prm.tree_max_leaves << ",\n";
    ofs << "    \"tree_type\": \"" << prm.tree_type << "\",\n";
    ofs << "    \"tree_max_aspect_ratio\": " << std::setprecision(6) << prm.tree_max_aspect_ratio << ",\n";
    ofs << "    \"coverage_alpha_threshold\": " << std::setprecision(6) << prm.coverage_alpha_threshold << ",\n";
    ofs << "    \"coverage_rect_threshold\": " << std::setprecision(6) << prm.coverage_rect_threshold << ",\n";
    ofs << "    \"tree_min_leaf_size\": " << prm.tree_min_leaf_size << ",\n";
    ofs << "    \"initial_opacity\": " << std::setprecision(6) << prm.initial_opacity << ",\n";
    ofs << "    \"splat_scale_multiplier\": " << std::setprecision(6) << prm.splat_scale_multiplier << ",\n";
    ofs << "    \"process_only_selected_frame\": " << (prm.process_only_selected_frame ? "true" : "false") << ",\n";
    ofs << "    \"selected_frame_number\": " << prm.selected_frame_number << ",\n";
    ofs << "    \"orient_gaussians_with_normals\": " << (prm.orient_gaussians_with_normals ? "true" : "false") << ",\n";
    ofs << "    \"scaling_lr\": " << std::setprecision(6) << prm.scaling_lr << ",\n";
    ofs << "    \"optimize_depth\": " << (prm.optimize_depth ? "true" : "false") << ",\n";
    ofs << "    \"enable_optimization\": " << (prm.enable_optimization ? "true" : "false") << ",\n";
    ofs << "    \"optimization_max_iters\": " << prm.optimization_max_iters << ",\n";
    ofs << "    \"lambda_depth\": " << std::setprecision(6) << prm.lambda_depth << "\n";
    ofs << "  },\n";
    ofs << "  \"placement\": {\n";
    ofs << "    \"oriented_with_normals\": "
        << (prm.orient_gaussians_with_normals ? "true" : "false") << "\n";
    ofs << "  },\n";
    const double optimization_breakdown_sum = gaussians->t_forward_ +
                                              gaussians->t_backward_ +
                                              gaussians->t_step_ +
                                              gaussians->t_tocuda_ +
                                              gaussians->t_optlist_ +
                                              gaussians->t_snapshot_;
    const double optimization_unaccounted = total_mapping_time - optimization_breakdown_sum;
    ofs << "  \"timings_seconds\": {\n";
    ofs << "    \"total_mapping\": " << std::setprecision(6) << total_mapping_time << ",\n";
    ofs << "    \"forward\": " << std::setprecision(6) << gaussians->t_forward_ << ",\n";
    ofs << "    \"backward\": " << std::setprecision(6) << gaussians->t_backward_ << ",\n";
    ofs << "    \"step\": " << std::setprecision(6) << gaussians->t_step_ << ",\n";
    ofs << "    \"opt_list_setup\": " << std::setprecision(6) << gaussians->t_optlist_ << ",\n";
    ofs << "    \"cpu_to_gpu\": " << std::setprecision(6) << gaussians->t_tocuda_ << ",\n";
    ofs << "    \"snapshot\": " << std::setprecision(6) << gaussians->t_snapshot_ << ",\n";
    ofs << "    \"optimization_unaccounted\": " << std::setprecision(6) << optimization_unaccounted << ",\n";
    ofs << "    \"total_adding\": " << std::setprecision(6) << total_adding_time << ",\n";
    ofs << "    \"total_extending\": " << std::setprecision(6) << total_extending_time << ",\n";
    ofs << "    \"tree_build\": " << std::setprecision(6) << dataset->t_tree_build_ << ",\n";
    ofs << "    \"tree_overlay\": " << std::setprecision(6) << dataset->t_tree_overlay_ << ",\n";
    ofs << "    \"tree_total\": " << std::setprecision(6) << dataset->t_tree_total_ << "\n";
    ofs << "  },\n";
    ofs << "  \"placed_source_counts\": {\n";
    ofs << "    \"from_lidar\": " << gaussians->inserted_from_lidar_ << ",\n";
    ofs << "    \"from_depth_completion\": " << gaussians->inserted_from_depth_completion_ << "\n";
    ofs << "  },\n";
    ofs << "  \"final_stats\": {\n";
    ofs << "    \"num_final_gaussians\": " << gaussians->getXYZ().size(0) << ",\n";
    ofs << "    \"train_psnr\": " << std::setprecision(6) << eval_metrics.train_psnr << ",\n";
    ofs << "    \"train_ssim\": " << std::setprecision(6) << eval_metrics.train_ssim << ",\n";
    ofs << "    \"train_lpips\": " << std::setprecision(6) << eval_metrics.train_lpips << ",\n";
    ofs << "    \"novel_psnr\": " << std::setprecision(6) << eval_metrics.novel_psnr << ",\n";
    ofs << "    \"novel_ssim\": " << std::setprecision(6) << eval_metrics.novel_ssim << ",\n";
    ofs << "    \"novel_lpips\": " << std::setprecision(6) << eval_metrics.novel_lpips << "\n";
    ofs << "  }\n";
    ofs << "}\n";
}

bool buildCoveredMaskForFrame(const Frame& cur_frame,
                              const Params& prm,
                              const std::shared_ptr<GaussianModel>& gaussians,
                              cv::Mat& covered_mask)
{
    if (!gaussians || !gaussians->is_init_)
    {
        return false;
    }
    if (!cur_frame.image_msg || !cur_frame.pose_msg)
    {
        return false;
    }

    const int width = static_cast<int>(cur_frame.image_msg->width);
    const int height = static_cast<int>(cur_frame.image_msg->height);
    if (width <= 0 || height <= 0)
    {
        return false;
    }

    Eigen::Quaterniond q_wc;
    Eigen::Vector3d t_wc;
    tf::quaternionMsgToEigen(cur_frame.pose_msg->pose.orientation, q_wc);
    tf::pointMsgToEigen(cur_frame.pose_msg->pose.position, t_wc);

    std::shared_ptr<Camera> viewpoint_cam = std::make_shared<Camera>();
    viewpoint_cam->setIntrinsic(width, height, prm.fx, prm.fy, prm.cx, prm.cy);
    viewpoint_cam->setPose(q_wc.toRotationMatrix(), t_wc);

    torch::NoGradGuard no_grad;
    torch::Tensor bg;
    if (gaussians->white_background_) bg = torch::ones({3}, torch::kFloat32).cuda();
    else bg = torch::zeros({3}, torch::kFloat32).cuda();

    auto render_pkg = render(viewpoint_cam, gaussians, bg, gaussians->apply_exposure_, true);
    auto rendered_alpha = 1 - std::get<2>(render_pkg).squeeze(0);

    const auto covered_mask_tensor = rendered_alpha
        .gt(static_cast<float>(prm.coverage_alpha_threshold))
        .to(torch::kUInt8)
        .mul(255)
        .contiguous()
        .to(torch::kCPU);

    covered_mask = cv::Mat(height, width, CV_8U);
    std::memcpy(covered_mask.data,
                covered_mask_tensor.data_ptr<uint8_t>(),
                static_cast<size_t>(height * width));
    return true;
}

}  // namespace

std::mutex m_buf;
std::condition_variable con;

std::queue<sensor_msgs::PointCloud2ConstPtr> point_buf;
std::queue<geometry_msgs::PoseStampedConstPtr> pose_buf;
std::queue<sensor_msgs::ImageConstPtr> image_buf;
std::queue<sensor_msgs::ImageConstPtr> depth_buf;

std::atomic<bool> exit_flag(false);
std::atomic<double> last_point_time(0.0);
std::atomic<bool> gaussians_initialized(false);

void pointCallback(const sensor_msgs::PointCloud2ConstPtr& point_msg) 
{
    m_buf.lock();
    point_buf.push(point_msg);
    last_point_time = ros::Time::now().toSec();
    m_buf.unlock();
}

void poseCallback(const geometry_msgs::PoseStampedConstPtr& pose_msg) 
{
    m_buf.lock();
    pose_buf.push(pose_msg);
    m_buf.unlock();
}

void imageCallback(const sensor_msgs::ImageConstPtr& image_msg) 
{
    m_buf.lock();
    image_buf.push(image_msg);
    m_buf.unlock();
}

void depthCallback(const sensor_msgs::ImageConstPtr& depth_msg) 
{
    m_buf.lock();
    depth_buf.push(depth_msg);
    m_buf.unlock();
}

bool getAlignedData(Frame& cur_frame)
{
    if (point_buf.empty() || pose_buf.empty() || image_buf.empty() || depth_buf.empty()) 
    {
        return false;
    }

    double frame_time = point_buf.front()->header.stamp.toSec();

    while (1) 
    {
        if (pose_buf.front()->header.stamp.toSec() < frame_time - 0.01) 
        {
            pose_buf.pop();
            if (pose_buf.empty()) 
            {
                return false;
            }
        } 
        else break;
    }
    if (pose_buf.front()->header.stamp.toSec() > frame_time + 0.01) 
    {
        point_buf.pop();
        return false;
    }

    while (1) 
    {
        if (image_buf.front()->header.stamp.toSec() < frame_time - 0.01) 
        {
            image_buf.pop();
            if (image_buf.empty()) 
            {
                return false;
            }
        } 
        else break;
    }
    if (image_buf.front()->header.stamp.toSec() > frame_time + 0.01) 
    {
        point_buf.pop();
        return false;
    }

    while (1) 
    {
        if (depth_buf.front()->header.stamp.toSec() < frame_time - 0.01) 
        {
            depth_buf.pop();
            if (depth_buf.empty()) 
            {
                return false;
            }
        } 
        else break;
    }
    if (depth_buf.front()->header.stamp.toSec() > frame_time + 0.01) 
    {
        point_buf.pop();
        return false;
    }

    auto cur_point = point_buf.front();
    auto cur_pose = pose_buf.front();
    auto cur_image = image_buf.front();
    auto cur_depth = depth_buf.front();

    cur_frame.point_msg = cur_point;
    cur_frame.pose_msg = cur_pose;
    cur_frame.image_msg = cur_image;
    cur_frame.depth_msg = cur_depth;

    point_buf.pop();
    pose_buf.pop();
    image_buf.pop();
    depth_buf.pop();

    return true;
}

void mapping(const YAML::Node& node, const std::string& result_path, const std::string& lpips_path)
{
    torch::jit::setGraphExecutorOptimize(false);

    Params prm(node);
    std::string result_root = prm.result_root;
    if (result_root.empty()) result_root = result_path;
    if (result_root.empty())
    {
        std::string pkg_path = ros::package::getPath("gaussian_lic");
        result_root = pkg_path + "/result";
    }
    fs::create_directories(result_root);

    const std::string timestamp = makeTimestampString();
    std::string run_folder_name = timestamp;
    run_folder_name += "_sel-" + std::to_string(prm.select_every_k_frame);
    run_folder_name += "_rgb-" + std::to_string(static_cast<int>(prm.rgb_edge_canny_low)) + "-" + std::to_string(static_cast<int>(prm.rgb_edge_canny_high));
    run_folder_name += prm.rgb_only_edge_map ? "_rgbmap-only" : "_rgbmap-combined";
    run_folder_name += "_tree-" + prm.tree_type;
    run_folder_name += "_leaves-" + std::to_string(prm.tree_max_leaves);
    if (prm.process_only_selected_frame)
    {
        if (prm.selected_frame_number >= 0)
        {
            run_folder_name += "_frame-" + std::to_string(prm.selected_frame_number);
        }
        else
        {
            run_folder_name += "_frame-on";
        }
    }
    run_folder_name += prm.orient_gaussians_with_normals ? "_normals-on" : "_normals-off";
    {
        std::ostringstream coverage_ss;
        coverage_ss << std::fixed << std::setprecision(2) << prm.coverage_alpha_threshold;
        run_folder_name += "_cov-" + coverage_ss.str();
    }
    if (!prm.enable_optimization)
    {
        run_folder_name += "_opt-off";
    }
    const std::string run_folder = joinPath(result_root, run_folder_name);
    fs::create_directories(run_folder);

    std::cout << "\n        [Result Root] " << result_root << std::endl;
    std::cout << "        [Run Folder] " << run_folder << std::endl;
    std::cout << "        [Optimization] " << (prm.enable_optimization ? "enabled" : "disabled") << std::endl;

    std::shared_ptr<GaussianModel> gaussians = std::make_shared<GaussianModel>(prm);
    std::shared_ptr<Dataset> dataset = std::make_shared<Dataset>(prm);
    int handled_keyframe_num = 0;
    if (prm.disable_file_writes) {
        dataset->setDepthOutputDir("");
        dataset->setNormalOutputDir("");
        dataset->setEdgeOutputDirs("", "", "");
        dataset->setTreeOutputDirs("", "", "");
        dataset->setCoverageOutputDir("");
    } else {
        dataset->setDepthOutputDir((fs::path(run_folder) / fs::path("depth")).string());
        dataset->setNormalOutputDir((fs::path(run_folder) / fs::path("normals")).string());
        dataset->setEdgeOutputDirs((fs::path(run_folder) / fs::path("edges") / fs::path("rgb")).string(),
                                   (fs::path(run_folder) / fs::path("edges") / fs::path("depth")).string(),
                                   (fs::path(run_folder) / fs::path("edges") / fs::path("combined")).string());
        dataset->setTreeOutputDirs((fs::path(run_folder) / fs::path("tree_output") / fs::path("rgb")).string(),
                                   (fs::path(run_folder) / fs::path("tree_output") / fs::path("depth")).string(),
                                   (fs::path(run_folder) / fs::path("tree_output") / fs::path("combined")).string());
        dataset->setCoverageOutputDir((fs::path(run_folder) / fs::path("coverage")).string());
    }
    const std::string optimization_snapshots_dir =
        prm.enable_optimization_snapshots
            ? (fs::path(run_folder) / fs::path("optimization_snapshots")).string()
            : std::string();
    if (!optimization_snapshots_dir.empty())
    {
        fs::create_directories(optimization_snapshots_dir);
    }

    std::chrono::steady_clock::time_point t_start, t_end;
    double total_mapping_time = 0;
    double total_adding_time = 0;
    double total_extending_time = 0;

    Frame cur_frame;
    while (!exit_flag)
    {
        /// [1] data alignment
        m_buf.lock();
        bool align_flag = getAlignedData(cur_frame);
        m_buf.unlock();
        if (!align_flag) continue;
        
        /// [2] add every frame
        const bool keyframe_candidate = ((dataset->all_frame_num_ + 1) % dataset->select_every_k_frame_ == 0);
        if (keyframe_candidate && gaussians->is_init_)
        {
            cv::Mat covered_mask;
            if (buildCoveredMaskForFrame(cur_frame, prm, gaussians, covered_mask))
            {
                dataset->setCurrentCoverageMask(covered_mask);
            }
            else
            {
                dataset->clearCurrentCoverageMask();
            }
        }
        else
        {
            dataset->clearCurrentCoverageMask();
        }

        t_start = std::chrono::steady_clock::now();
        dataset->addFrame(cur_frame);
        torch::cuda::synchronize();
        t_end = std::chrono::steady_clock::now();
        if (dataset->is_keyframe_current_)
        {
            if (dataset->max_keyframes_handled_ != -1 && handled_keyframe_num >= dataset->max_keyframes_handled_)
            {
                std::cout << "\033[1;33m Reached max_keyframes_handled="
                          << dataset->max_keyframes_handled_
                          << ", stopping.\033[0m" << std::endl;
                exit_flag = true;
                break;
            }

            handled_keyframe_num += 1;
            total_adding_time += std::chrono::duration_cast<std::chrono::duration<double>>(t_end - t_start).count();
            std::cout << "\033[1;33m     Cur Frame " << dataset->all_frame_num_ - 1 << ",\033[0m";
        }
        else continue;

        bool skip_extend = false;
        if (dataset->pointcloud_.empty())
        {
            std::cout << "\033[1;31m No sampled points for this keyframe.\033[0m" << std::endl;
            if (dataset->max_keyframes_handled_ != -1 && handled_keyframe_num >= dataset->max_keyframes_handled_)
            {
                exit_flag = true;
            }
            // If gaussians are already initialized, we still want to run optimization
            // on this keyframe even if we didn't sample new points; only skip the
            // extend step which adds new gaussians from the samples.
            if (gaussians->is_init_)
            {
                skip_extend = true;
            }
            else
            {
                // Can't initialize without sampled points, so continue as before.
                continue;
            }
        }

        if (!gaussians->is_init_)
        {
            if (!dataset->coverage_output_dir_.empty() && !dataset->train_cameras_.empty())
            {
                std::shared_ptr<Camera> viewpoint_cam = dataset->train_cameras_.back();
                cv::Mat coverage_bgr(viewpoint_cam->image_height_,
                                     viewpoint_cam->image_width_,
                                     CV_8UC3,
                                     cv::Scalar(0, 0, 255));
                std::string frame_name = viewpoint_cam->image_name_;
                size_t ext_pos = frame_name.find_last_of('.');
                if (ext_pos != std::string::npos)
                {
                    frame_name = frame_name.substr(0, ext_pos);
                }
                const std::string coverage_path =
                    (fs::path(dataset->coverage_output_dir_) /
                     fs::path("gaussian_coverage_" + frame_name + ".png")).string();
                cv::imwrite(coverage_path, coverage_bgr);
            }

            /// [3] initialize map
            gaussians->is_init_ = true;
            gaussians_initialized = true;
            gaussians->initialize(dataset);
            gaussians->trainingSetup();
        }
        else 
        {
            /// [4] extend map (skip if no sampled points)
            if (!skip_extend)
            {
                t_start = std::chrono::steady_clock::now();
                extend(dataset, gaussians);
                torch::cuda::synchronize();
                t_end = std::chrono::steady_clock::now();
                total_extending_time += std::chrono::duration_cast<std::chrono::duration<double>>(t_end - t_start).count();
            }
        }

        /// [5] optimize map
        if (prm.enable_optimization)
        {
            t_start = std::chrono::steady_clock::now();
            double updated_num = optimize(dataset,
                                          gaussians,
                                          optimization_snapshots_dir,
                                          gaussians->save_snapshot_images_,
                                          lpips_path);
            torch::cuda::synchronize();
            t_end = std::chrono::steady_clock::now();
            total_mapping_time += std::chrono::duration_cast<std::chrono::duration<double>>(t_end - t_start).count();
            std::cout << std::fixed << std::setprecision(2)
                      << "\033[1;36m Update " << updated_num / 10000
                      << "w GS per Iter \033[0m" << std::endl;
        }
        else
        {
            std::cout << "\033[1;36m Optimization disabled\033[0m" << std::endl;
        }

        if (prm.process_only_selected_frame && dataset->is_keyframe_current_ &&
            prm.selected_frame_number >= 0 && dataset->all_frame_num_ - 1 == prm.selected_frame_number)
        {
            if (prm.enable_optimization && gaussians->is_init_ && !dataset->train_cameras_.empty())
            {
                const std::string& selected_frame_name = dataset->train_cameras_.back()->image_name_;
                int& selected_frame_opt_count = gaussians->frame_optimization_counts_[selected_frame_name];
                while (selected_frame_opt_count < prm.optimization_max_iters)
                {
                    std::cout << "\n    Continuing optimization on selected frame " << selected_frame_name
                              << " (" << selected_frame_opt_count << "/" << prm.optimization_max_iters << ")" << std::endl;
                    t_start = std::chrono::steady_clock::now();
                    double updated_num = optimize(dataset,
                                                  gaussians,
                                                  optimization_snapshots_dir,
                                                  gaussians->save_snapshot_images_,
                                                  lpips_path);
                    torch::cuda::synchronize();
                    t_end = std::chrono::steady_clock::now();
                    total_mapping_time += std::chrono::duration_cast<std::chrono::duration<double>>(t_end - t_start).count();
                    std::cout << std::fixed << std::setprecision(2)
                              << "\033[1;36m Update " << updated_num / 10000
                              << "w GS per Iter \033[0m" << std::endl;
                }
            }
            exit_flag = true;
            break;
        }

        if (dataset->max_keyframes_handled_ != -1 && handled_keyframe_num >= dataset->max_keyframes_handled_)
        {
            exit_flag = true;
        }
    }

    /// [6] evaluation
    const double optimization_breakdown_sum = gaussians->t_forward_ +
                                              gaussians->t_backward_ +
                                              gaussians->t_step_ +
                                              gaussians->t_tocuda_ +
                                              gaussians->t_optlist_ +
                                              gaussians->t_snapshot_;
    const double optimization_unaccounted = total_mapping_time - optimization_breakdown_sum;
    std::cout << "\n     🎉 Runtime Statistics 🎉\n";
    std::cout << std::fixed << std::setprecision(2) << "\n        [Total Optimization Time] " << total_mapping_time << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "         1) Forward " << gaussians->t_forward_ << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "         2) Backward " << gaussians->t_backward_ << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "         3) Step " << gaussians->t_step_ << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "         4) CPU2GPU " << gaussians->t_tocuda_ << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "         5) OptList Setup " << gaussians->t_optlist_ << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "         6) Snapshot Save " << gaussians->t_snapshot_ << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "         7) Optimization Unaccounted " << optimization_unaccounted << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "        [Total Adding Time] " << total_adding_time << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "        [Total Extending Time] " << total_extending_time << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "        [Tree Build Time] " << dataset->t_tree_build_ << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "        [Tree Overlay Time] " << dataset->t_tree_overlay_ << "s" << std::endl;
    std::cout << std::fixed << std::setprecision(2) << "        [Tree Total Time] " << dataset->t_tree_total_ << "s" << std::endl;
    std::cout << "        [Placed from LiDAR] " << gaussians->inserted_from_lidar_ << std::endl;
    std::cout << "        [Placed from Depth Completion] " << gaussians->inserted_from_depth_completion_ << std::endl;
    torch::NoGradGuard no_grad;
    EvalMetrics eval_metrics = evaluateVisualQuality(dataset, gaussians, run_folder, lpips_path);
    std::string map_name_suffix;
    if (run_folder_name.rfind(timestamp, 0) == 0 && run_folder_name.size() > timestamp.size())
    {
        map_name_suffix = run_folder_name.substr(timestamp.size());
    }
    gaussians->saveMap(run_folder, map_name_suffix);

    const std::string run_info_json_path = joinPath(run_folder, "run_info.json");
    writeRunInfoJson(run_info_json_path,
                     result_root,
                     run_folder,
                     run_folder_name,
                     prm,
                     total_mapping_time,
                     total_adding_time,
                     total_extending_time,
                     dataset,
                     gaussians,
                     eval_metrics);
    std::cout << "        [Run Info JSON] " << run_info_json_path << std::endl;

    std::cout << "\n\n😋 Gaussian-LIC Done!\n\n\n";
    ros::shutdown();
}

int main(int argc, char** argv)
{
    std::cout << "\n\n😋 Gaussian-LIC Ready!\n\n\n";
    ros::init(argc, argv, "gaussianlic");
    ros::NodeHandle nh("~");
    ros::Rate loop_rate(1000);
    image_transport::ImageTransport it_(nh);

    ros::Subscriber sub_point = nh.subscribe("/points_for_gs", 10000, pointCallback);
    ros::Subscriber sub_pose = nh.subscribe("/pose_for_gs", 10000, poseCallback);
    image_transport::Subscriber image_sub = it_.subscribe("/image_for_gs", 10000, imageCallback);
    image_transport::Subscriber depth_sub = it_.subscribe("/depth_for_gs", 10000, depthCallback);

    std::string config_path;
    nh.param<std::string>("config_path", config_path, "");
    YAML::Node config_node = YAML::LoadFile(config_path);
    std::string result_path;
    nh.param<std::string>("result_path", result_path, "");
    std::string lpips_path;
    nh.param<std::string>("lpips_path", lpips_path, "");

    std::thread mapping_process(mapping, config_node, result_path, lpips_path);
    std::thread monitor_thread([](){
        while (!exit_flag) 
        {
            double now = ros::Time::now().toSec();
            if (gaussians_initialized && (now - last_point_time > 5.0)) 
            {
                m_buf.lock();
                if (point_buf.empty()) exit_flag = true;
                m_buf.unlock();
            } 
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }
    });
    
    ros::spin();

    mapping_process.join();
    monitor_thread.join();
    
    return 0;
}