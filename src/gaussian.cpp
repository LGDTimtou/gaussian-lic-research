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
#include <cstdint>
#include <cstring>
#include <cctype>
#include <torch/script.h>
#include <memory>

#include <pcl/features/integral_image_normal.h>

namespace fs = std::filesystem;

namespace {

bool violatesAspectRatio(const cv::Rect& rect, double max_aspect_ratio)
{
    if (max_aspect_ratio <= 0.0 || !std::isfinite(max_aspect_ratio))
    {
        return false;
    }

    const double width = static_cast<double>(rect.width);
    const double height = static_cast<double>(rect.height);
    return width > height * max_aspect_ratio || height > width * max_aspect_ratio;
}

int edgeCountInRect(const cv::Mat& edge_map, const cv::Rect& rect)
{
    return cv::countNonZero(edge_map(rect));
}

int edgeCountDifferenceForMidSplit(const cv::Mat& edge_map, const cv::Rect& rect, bool split_vertical)
{
    if (split_vertical)
    {
        const int w_left = rect.width / 2;
        const int w_right = rect.width - w_left;
        if (w_left <= 0 || w_right <= 0)
        {
            return -1;
        }

        const cv::Rect left(rect.x, rect.y, w_left, rect.height);
        const cv::Rect right(rect.x + w_left, rect.y, w_right, rect.height);
        return std::abs(edgeCountInRect(edge_map, left) - edgeCountInRect(edge_map, right));
    }

    const int h_top = rect.height / 2;
    const int h_bottom = rect.height - h_top;
    if (h_top <= 0 || h_bottom <= 0)
    {
        return -1;
    }

    const cv::Rect top(rect.x, rect.y, rect.width, h_top);
    const cv::Rect bottom(rect.x, rect.y + h_top, rect.width, h_bottom);
    return std::abs(edgeCountInRect(edge_map, top) - edgeCountInRect(edge_map, bottom));
}

bool chooseKdTreeSplitVertical(const cv::Mat& edge_map,
                               const cv::Rect& rect,
                               double max_aspect_ratio)
{
    if (violatesAspectRatio(rect, max_aspect_ratio))
    {
        return rect.width >= rect.height;
    }

    const int vertical_difference = edgeCountDifferenceForMidSplit(edge_map, rect, true);
    const int horizontal_difference = edgeCountDifferenceForMidSplit(edge_map, rect, false);
    if (vertical_difference != horizontal_difference)
    {
        return vertical_difference > horizontal_difference;
    }

    return rect.width >= rect.height;
}

// Fraction of pixels in a rectangle that must be covered to consider the
// rectangle fully covered. Default 1.0 (100%). Can be updated at runtime
// by calling setRectCoverageFraction.
static double g_rect_coverage_fraction = 1.0;

void setRectCoverageFraction(double f)
{
    if (!std::isfinite(f)) return;
    if (f < 0.0) f = 0.0;
    if (f > 1.0) f = 1.0;
    g_rect_coverage_fraction = f;
}

struct SnapshotEntry
{
    std::string snapshot_name;
    int optimization_count;
    std::string render_image;
    double psnr;
    double ssim;
    double lpips;
};

struct FrameSnapshotEntry
{
    std::string frame_name;
    std::string gt_image;
    std::vector<SnapshotEntry> snapshots;
};

struct SnapshotManifestCache
{
    std::string root_path;
    std::vector<FrameSnapshotEntry> frames;
    std::unordered_map<std::string, size_t> frame_index_by_name;
};

struct LpipsCache
{
    bool attempted = false;
    bool ready = false;
    std::string root_path;
    torch::jit::script::Module module;
};

LpipsCache& getLpipsCache()
{
    static LpipsCache cache;
    return cache;
}

SnapshotManifestCache& getSnapshotManifestCache()
{
    static SnapshotManifestCache cache;
    return cache;
}

std::string jsonEscape(const std::string& input)
{
    std::string out;
    out.reserve(input.size());
    for (char c : input)
    {
        switch (c)
        {
            case '\\': out += "\\\\"; break;
            case '"': out += "\\\""; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (static_cast<unsigned char>(c) < 0x20)
                {
                    std::ostringstream ss;
                    ss << "\\u"
                       << std::hex << std::setw(4) << std::setfill('0')
                       << static_cast<int>(static_cast<unsigned char>(c));
                    out += ss.str();
                }
                else
                {
                    out += c;
                }
        }
    }
    return out;
}

std::string formatJsonNumber(double value)
{
    if (std::isnan(value) || std::isinf(value))
    {
        return "null";
    }
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(6) << value;
    return ss.str();
}

void writeSnapshotManifest(const std::string& output_root)
{
    SnapshotManifestCache& cache = getSnapshotManifestCache();
    const fs::path json_path = fs::path(output_root) / fs::path("snapshots.json");
    std::ofstream ofs(json_path);
    if (!ofs.is_open())
    {
        std::cerr << "Failed to open snapshot manifest output path: " << json_path << std::endl;
        return;
    }

    ofs << "{\n";
    ofs << "  \"frames\": [\n";
    for (size_t i = 0; i < cache.frames.size(); ++i)
    {
        const FrameSnapshotEntry& frame = cache.frames[i];
        ofs << "    {\n";
        ofs << "      \"frame_name\": \"" << jsonEscape(frame.frame_name) << "\",\n";
        ofs << "      \"gt_image\": \"" << jsonEscape(frame.gt_image) << "\",\n";
        ofs << "      \"snapshots\": [\n";
        for (size_t j = 0; j < frame.snapshots.size(); ++j)
        {
            const SnapshotEntry& snap = frame.snapshots[j];
            ofs << "        {\n";
            ofs << "          \"snapshot_name\": \"" << jsonEscape(snap.snapshot_name) << "\",\n";
            ofs << "          \"optimization_count\": " << snap.optimization_count << ",\n";
            ofs << "          \"render_image\": \"" << jsonEscape(snap.render_image) << "\",\n";
            ofs << "          \"psnr\": " << formatJsonNumber(snap.psnr) << ",\n";
            ofs << "          \"ssim\": " << formatJsonNumber(snap.ssim) << ",\n";
            ofs << "          \"lpips\": " << formatJsonNumber(snap.lpips) << "\n";
            ofs << "        }" << (j + 1 < frame.snapshots.size() ? "," : "") << "\n";
        }
        ofs << "      ]\n";
        ofs << "    }" << (i + 1 < cache.frames.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n";
    ofs << "}\n";
}

void updateSnapshotManifest(const std::string& output_root,
                            const std::string& frame_name,
                            const std::string& gt_image,
                            const SnapshotEntry& snapshot)
{
    SnapshotManifestCache& cache = getSnapshotManifestCache();
    if (cache.root_path != output_root)
    {
        cache.root_path = output_root;
        cache.frames.clear();
        cache.frame_index_by_name.clear();
    }

    auto it = cache.frame_index_by_name.find(frame_name);
    size_t frame_idx;
    if (it == cache.frame_index_by_name.end())
    {
        frame_idx = cache.frames.size();
        cache.frame_index_by_name[frame_name] = frame_idx;
        FrameSnapshotEntry new_frame;
        new_frame.frame_name = frame_name;
        new_frame.gt_image = gt_image;
        cache.frames.push_back(new_frame);
    }
    else
    {
        frame_idx = it->second;
    }

    cache.frames[frame_idx].gt_image = gt_image;
    cache.frames[frame_idx].snapshots.push_back(snapshot);
    writeSnapshotManifest(output_root);
}

bool ensureLpipsLoaded(const std::string& lpips_path)
{
    if (lpips_path.empty())
    {
        return false;
    }

    LpipsCache& cache = getLpipsCache();
    if (cache.root_path == lpips_path)
    {
        return cache.ready;
    }

    cache.attempted = true;
    cache.ready = false;
    cache.root_path = lpips_path;
    try
    {
        cache.module = torch::jit::load(lpips_path + "/lpips_alex.pt");
        cache.module.to(torch::kCUDA);
        cache.module.eval();
        cache.ready = true;
    }
    catch (const c10::Error& e)
    {
        std::cerr << "lpips model loading failed: " << e.what() << std::endl;
        cache.ready = false;
    }

    return cache.ready;
}

double computeLpips(const torch::Tensor& rendered_image,
                    const torch::Tensor& gt_image,
                    const std::string& lpips_path)
{
    if (!ensureLpipsLoaded(lpips_path))
    {
        return std::numeric_limits<double>::quiet_NaN();
    }

    LpipsCache& cache = getLpipsCache();
    std::vector<torch::jit::IValue> inputs;
    inputs.push_back(rendered_image.unsqueeze(0));
    inputs.push_back(gt_image.unsqueeze(0));
    return cache.module.forward(inputs).toTensor().item<double>();
}

std::string removeExtension(const std::string& filename)
{
    size_t ext_pos = filename.find_last_of('.');
    if (ext_pos == std::string::npos)
    {
        return filename;
    }
    return filename.substr(0, ext_pos);
}

bool shouldSaveSnapshot(int frame_optimization_count)
{
    if (frame_optimization_count <= 10) return true;
    if (frame_optimization_count <= 20) return (frame_optimization_count % 2) == 0;
    if (frame_optimization_count <= 50) return (frame_optimization_count % 5) == 0;
    return (frame_optimization_count % 10) == 0;
}

void saveIntermediateSnapshot(const std::string& intermediate_output_root,
                              bool save_snapshot_images,
                              const std::shared_ptr<Camera>& viewpoint_cam,
                              const torch::Tensor& rendered_image,
                              const torch::Tensor& gt_image,
                              int frame_optimization_count,
                              bool is_baseline,
                              double psnr,
                              double ssim,
                              double lpips)
{
    if (intermediate_output_root.empty())
    {
        return;
    }

    const std::string frame_name = removeExtension(viewpoint_cam->image_name_);
    const bool write_images = save_snapshot_images;
    const fs::path frame_dir = fs::path(intermediate_output_root) / fs::path(frame_name);
    if (write_images)
    {
        fs::create_directories(frame_dir);
    }

    const int H = rendered_image.size(1);
    const int W = rendered_image.size(2);

    std::string snapshot_name;
    std::string render_name;
    if (is_baseline)
    {
        snapshot_name = "baseline";
        render_name = "render_baseline.png";
    }
    else
    {
        std::ostringstream snapshot_ss;
        snapshot_ss << "opt_" << std::setw(6) << std::setfill('0') << frame_optimization_count;
        snapshot_name = snapshot_ss.str();
        render_name = "render_" + snapshot_name + ".png";
    }

    if (write_images)
    {
        torch::Tensor render_cpu = rendered_image.to(torch::kCPU).permute({1, 2, 0}).contiguous();
        render_cpu = render_cpu.mul(255).clamp(0, 255).to(torch::kU8);
        cv::Mat render_img(H, W, CV_8UC3, render_cpu.data_ptr<uint8_t>());
        cv::cvtColor(render_img, render_img, cv::COLOR_RGB2BGR);
        cv::imwrite((frame_dir / fs::path(render_name)).string(), render_img);
    }

    std::string gt_rel_path;
    if (write_images)
    {
        const fs::path gt_path = frame_dir / fs::path("gt.png");
        if (!fs::exists(gt_path))
        {
            torch::Tensor gt_cpu = gt_image.to(torch::kCPU).permute({1, 2, 0}).contiguous();
            gt_cpu = gt_cpu.mul(255).clamp(0, 255).to(torch::kU8);
            cv::Mat gt_img(H, W, CV_8UC3, gt_cpu.data_ptr<uint8_t>());
            cv::cvtColor(gt_img, gt_img, cv::COLOR_RGB2BGR);
            cv::imwrite(gt_path.string(), gt_img);
        }
        gt_rel_path = frame_name + "/gt.png";
    }
    else
    {
        gt_rel_path = "";
    }
    SnapshotEntry snapshot;
    snapshot.snapshot_name = snapshot_name;
    snapshot.optimization_count = frame_optimization_count;
    snapshot.render_image = write_images ? frame_name + "/" + render_name : "";
    snapshot.psnr = psnr;
    snapshot.ssim = ssim;
    snapshot.lpips = lpips;
    updateSnapshotManifest(intermediate_output_root, frame_name, gt_rel_path, snapshot);
}

}  // namespace

struct PixelPosition 
{
    int u, v;
};

bool isRectFullyCovered(const cv::Rect& rect, const cv::Mat& covered_mask)
{
    if (covered_mask.empty())
    {
        return false;
    }
    cv::Rect image_rect(0, 0, covered_mask.cols, covered_mask.rows);
    cv::Rect clipped = rect & image_rect;
    if (clipped.width <= 0 || clipped.height <= 0)
    {
        return false;
    }
    const int covered_pixels = cv::countNonZero(covered_mask(clipped));
    const double required = static_cast<double>(clipped.area()) * g_rect_coverage_fraction;
    const int required_pixels = static_cast<int>(std::ceil(required - 1e-12));
    return covered_pixels >= required_pixels;
}

cv::Mat computeNormalVisualizationFromDepth(const cv::Mat& depth_map,
                                            double fx,
                                            double fy,
                                            double cx,
                                            double cy)
{
    if (depth_map.empty() || depth_map.type() != CV_32FC1)
    {
        return cv::Mat();
    }

    cv::Mat depth_clean = depth_map.clone();
    cv::patchNaNs(depth_clean, 0.0f);

    const int width = depth_clean.cols;
    const int height = depth_clean.rows;
    if (width <= 0 || height <= 0)
    {
        return cv::Mat();
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    cloud->width = static_cast<std::uint32_t>(width);
    cloud->height = static_cast<std::uint32_t>(height);
    cloud->is_dense = false;
    cloud->points.resize(static_cast<size_t>(width) * static_cast<size_t>(height));

    for (int v = 0; v < height; ++v)
    {
        for (int u = 0; u < width; ++u)
        {
            pcl::PointXYZ& point = cloud->points[static_cast<size_t>(v) * static_cast<size_t>(width) + static_cast<size_t>(u)];
            const float depth = depth_clean.at<float>(v, u);
            if (std::isfinite(depth) && depth > 0.0f)
            {
                point.x = static_cast<float>((static_cast<double>(u) - cx) * depth / fx);
                point.y = static_cast<float>((static_cast<double>(v) - cy) * depth / fy);
                point.z = depth;
            }
            else
            {
                point.x = std::numeric_limits<float>::quiet_NaN();
                point.y = std::numeric_limits<float>::quiet_NaN();
                point.z = std::numeric_limits<float>::quiet_NaN();
            }
        }
    }

    pcl::IntegralImageNormalEstimation<pcl::PointXYZ, pcl::Normal> normal_estimator;
    normal_estimator.setNormalEstimationMethod(normal_estimator.AVERAGE_3D_GRADIENT);
    normal_estimator.setNormalSmoothingSize(8.0f);
    normal_estimator.setDepthDependentSmoothing(false);
    normal_estimator.setMaxDepthChangeFactor(0.03f);
    normal_estimator.setInputCloud(cloud);

    pcl::PointCloud<pcl::Normal> normals;
    normal_estimator.compute(normals);
    if (normals.size() != cloud->size())
    {
        return cv::Mat();
    }

    cv::Mat normal_vis(height, width, CV_8UC3, cv::Scalar(127, 127, 255));
    cv::Mat invalid_mask(height, width, CV_8U, cv::Scalar(255));
    for (int v = 0; v < height; ++v)
    {
        for (int u = 0; u < width; ++u)
        {
            const pcl::Normal& normal = normals.points[static_cast<size_t>(v) * static_cast<size_t>(width) + static_cast<size_t>(u)];
            if (!std::isfinite(normal.normal_x) || !std::isfinite(normal.normal_y) || !std::isfinite(normal.normal_z))
            {
                continue;
            }

            const auto to_u8 = [](float value) -> std::uint8_t {
                const float mapped = std::clamp(value * 0.5f + 0.5f, 0.0f, 1.0f);
                return static_cast<std::uint8_t>(std::lround(mapped * 255.0f));
            };

            normal_vis.at<cv::Vec3b>(v, u) = cv::Vec3b(
                to_u8(normal.normal_x),
                to_u8(normal.normal_y),
                to_u8(normal.normal_z));
            invalid_mask.at<std::uint8_t>(v, u) = 0;
        }
    }

    // Fill invalid normal pixels to avoid black/empty seams at depth discontinuities.
    if (cv::countNonZero(invalid_mask) > 0 && cv::countNonZero(invalid_mask) < (width * height))
    {
        std::vector<cv::Mat> channels;
        cv::split(normal_vis, channels);
        for (auto& ch : channels)
        {
            cv::inpaint(ch, invalid_mask, ch, 3.0, cv::INPAINT_TELEA);
        }
        cv::merge(channels, normal_vis);
    }

    return normal_vis;
}

struct NormalMapData
{
    cv::Mat normals_cam;  // CV_32FC3, unit normals in camera frame
    cv::Mat valid_mask;   // CV_8U, 255 where normal is valid
    cv::Mat normal_vis;   // CV_8UC3, visualization map
};

bool quaternionFromZAxisToNormal(const Eigen::Vector3d& normal,
                                 Eigen::Vector4f& quat_wxyz)
{
    if (!std::isfinite(normal.x()) || !std::isfinite(normal.y()) || !std::isfinite(normal.z()))
    {
        return false;
    }
    const double nrm = normal.norm();
    if (nrm < 1e-8)
    {
        return false;
    }

    Eigen::Quaterniond q;
    q.setFromTwoVectors(Eigen::Vector3d::UnitZ(), normal / nrm);
    if (!std::isfinite(q.w()) || !std::isfinite(q.x()) || !std::isfinite(q.y()) || !std::isfinite(q.z()))
    {
        return false;
    }

    if (q.w() < 0.0)
    {
        q.coeffs() *= -1.0;
    }

    quat_wxyz = Eigen::Vector4f(static_cast<float>(q.w()),
                                static_cast<float>(q.x()),
                                static_cast<float>(q.y()),
                                static_cast<float>(q.z()));
    return true;
}

NormalMapData computeNormalMapDataFromDepth(const cv::Mat& depth_map,
                                            double fx,
                                            double fy,
                                            double cx,
                                            double cy)
{
    NormalMapData out;
    if (depth_map.empty() || depth_map.type() != CV_32FC1)
    {
        return out;
    }

    cv::Mat depth_clean = depth_map.clone();
    cv::patchNaNs(depth_clean, 0.0f);

    const int width = depth_clean.cols;
    const int height = depth_clean.rows;
    if (width <= 0 || height <= 0)
    {
        return out;
    }

    pcl::PointCloud<pcl::PointXYZ>::Ptr cloud(new pcl::PointCloud<pcl::PointXYZ>());
    cloud->width = static_cast<std::uint32_t>(width);
    cloud->height = static_cast<std::uint32_t>(height);
    cloud->is_dense = false;
    cloud->points.resize(static_cast<size_t>(width) * static_cast<size_t>(height));

    for (int v = 0; v < height; ++v)
    {
        for (int u = 0; u < width; ++u)
        {
            pcl::PointXYZ& point = cloud->points[static_cast<size_t>(v) * static_cast<size_t>(width) + static_cast<size_t>(u)];
            const float depth = depth_clean.at<float>(v, u);
            if (std::isfinite(depth) && depth > 0.0f)
            {
                point.x = static_cast<float>((static_cast<double>(u) - cx) * depth / fx);
                point.y = static_cast<float>((static_cast<double>(v) - cy) * depth / fy);
                point.z = depth;
            }
            else
            {
                point.x = std::numeric_limits<float>::quiet_NaN();
                point.y = std::numeric_limits<float>::quiet_NaN();
                point.z = std::numeric_limits<float>::quiet_NaN();
            }
        }
    }

    pcl::IntegralImageNormalEstimation<pcl::PointXYZ, pcl::Normal> normal_estimator;
    normal_estimator.setNormalEstimationMethod(normal_estimator.AVERAGE_3D_GRADIENT);
    normal_estimator.setNormalSmoothingSize(8.0f);
    normal_estimator.setDepthDependentSmoothing(false);
    normal_estimator.setMaxDepthChangeFactor(0.03f);
    normal_estimator.setInputCloud(cloud);

    pcl::PointCloud<pcl::Normal> normals;
    normal_estimator.compute(normals);
    if (normals.size() != cloud->size())
    {
        return out;
    }

    out.normals_cam = cv::Mat(height, width, CV_32FC3, cv::Scalar(0.0f, 0.0f, 1.0f));
    out.valid_mask = cv::Mat(height, width, CV_8U, cv::Scalar(0));
    out.normal_vis = cv::Mat(height, width, CV_8UC3, cv::Scalar(127, 127, 255));
    cv::Mat invalid_mask(height, width, CV_8U, cv::Scalar(255));

    const auto to_u8 = [](float value) -> std::uint8_t {
        const float mapped = std::clamp(value * 0.5f + 0.5f, 0.0f, 1.0f);
        return static_cast<std::uint8_t>(std::lround(mapped * 255.0f));
    };

    for (int v = 0; v < height; ++v)
    {
        for (int u = 0; u < width; ++u)
        {
            const pcl::Normal& normal = normals.points[static_cast<size_t>(v) * static_cast<size_t>(width) + static_cast<size_t>(u)];
            if (!std::isfinite(normal.normal_x) || !std::isfinite(normal.normal_y) || !std::isfinite(normal.normal_z))
            {
                continue;
            }

            Eigen::Vector3f n(normal.normal_x, normal.normal_y, normal.normal_z);
            const float norm = n.norm();
            if (!(norm > 1e-8f))
            {
                continue;
            }
            n /= norm;

            out.normals_cam.at<cv::Vec3f>(v, u) = cv::Vec3f(n.x(), n.y(), n.z());
            out.valid_mask.at<std::uint8_t>(v, u) = 255;
            invalid_mask.at<std::uint8_t>(v, u) = 0;
            out.normal_vis.at<cv::Vec3b>(v, u) = cv::Vec3b(to_u8(n.x()), to_u8(n.y()), to_u8(n.z()));
        }
    }

    if (cv::countNonZero(invalid_mask) > 0 && cv::countNonZero(invalid_mask) < (width * height))
    {
        std::vector<cv::Mat> channels;
        cv::split(out.normal_vis, channels);
        for (auto& ch : channels)
        {
            cv::inpaint(ch, invalid_mask, ch, 3.0, cv::INPAINT_TELEA);
        }
        cv::merge(channels, out.normal_vis);
    }

    return out;
}

std::vector<cv::Rect> buildQuadtreeLeavesLevelwise(const cv::Mat& edge_map,
                                                   int max_leaves,
                                                   const cv::Mat& covered_mask,
                                                   int min_leaf_size)
{
    std::vector<cv::Rect> final_leaves;
    if (edge_map.empty() || edge_map.rows <= 0 || edge_map.cols <= 0)
    {
        return final_leaves;
    }

    std::vector<cv::Rect> frontier;
    frontier.reserve(1);
    frontier.emplace_back(0, 0, edge_map.cols, edge_map.rows);

    int leaf_count = 1;
    const int leaf_limit = (max_leaves > 0) ? max_leaves : std::numeric_limits<int>::max();

    while (!frontier.empty())
    {
        std::vector<cv::Rect> next_frontier;
        next_frontier.reserve(frontier.size() * 4);
        bool level_split_happened = false;
        bool limit_reached = false;

        for (const auto& rect : frontier)
        {
            if (rect.width <= 0 || rect.height <= 0)
            {
                continue;
            }

            // Keep at least a minimum outer size (configurable).
            if (rect.width < min_leaf_size || rect.height < min_leaf_size)
            {
                final_leaves.push_back(rect);
                continue;
            }

            if (isRectFullyCovered(rect, covered_mask))
            {
                final_leaves.push_back(rect);
                continue;
            }

            const bool has_edge = cv::countNonZero(edge_map(rect)) > 0;
            if (!has_edge)
            {
                final_leaves.push_back(rect);
                continue;
            }

            const int w1 = rect.width / 2;
            const int h1 = rect.height / 2;
            const int w2 = rect.width - w1;
            const int h2 = rect.height - h1;
            if (w1 <= 0 || h1 <= 0 || w2 <= 0 || h2 <= 0)
            {
                final_leaves.push_back(rect);
                continue;
            }

            if (leaf_count + 3 <= leaf_limit)
            {
                next_frontier.emplace_back(rect.x, rect.y, w1, h1);
                next_frontier.emplace_back(rect.x + w1, rect.y, w2, h1);
                next_frontier.emplace_back(rect.x, rect.y + h1, w1, h2);
                next_frontier.emplace_back(rect.x + w1, rect.y + h1, w2, h2);
                leaf_count += 3;
                level_split_happened = true;
                if (leaf_count >= leaf_limit)
                {
                    limit_reached = true;
                }
            }
            else
            {
                final_leaves.push_back(rect);
                limit_reached = true;
            }
        }

        if (!level_split_happened)
        {
            break;
        }

        if (limit_reached)
        {
            final_leaves.insert(final_leaves.end(), next_frontier.begin(), next_frontier.end());
            break;
        }

        frontier = std::move(next_frontier);
    }

    return final_leaves;
}

std::vector<cv::Rect> buildKdTreeLeavesLevelwise(const cv::Mat& edge_map,
                                                 int max_leaves,
                                                 const cv::Mat& covered_mask,
                                                 double max_aspect_ratio,
                                                 int min_leaf_size)
{
    std::vector<cv::Rect> final_leaves;
    if (edge_map.empty() || edge_map.rows <= 0 || edge_map.cols <= 0)
    {
        return final_leaves;
    }

    std::vector<cv::Rect> frontier;
    frontier.reserve(1);
    frontier.emplace_back(0, 0, edge_map.cols, edge_map.rows);

    int leaf_count = 1;
    const int leaf_limit = (max_leaves > 0) ? max_leaves : std::numeric_limits<int>::max();

    while (!frontier.empty())
    {
        std::vector<cv::Rect> next_frontier;
        next_frontier.reserve(frontier.size() * 2);
        bool level_split_happened = false;
        bool limit_reached = false;

        for (const auto& rect : frontier)
        {
            if (rect.width <= 0 || rect.height <= 0)
            {
                continue;
            }

            if (isRectFullyCovered(rect, covered_mask))
            {
                final_leaves.push_back(rect);
                continue;
            }

            const bool has_edge = cv::countNonZero(edge_map(rect)) > 0;
            if (!has_edge)
            {
                final_leaves.push_back(rect);
                continue;
            }

            const bool split_vertical = chooseKdTreeSplitVertical(edge_map, rect, max_aspect_ratio);
            if ((split_vertical && rect.width < min_leaf_size) || (!split_vertical && rect.height < min_leaf_size))
            {
                final_leaves.push_back(rect);
                continue;
            }

            if (leaf_count + 1 <= leaf_limit)
            {
                if (split_vertical)
                {
                    const int w_left = rect.width / 2;
                    const int w_right = rect.width - w_left;
                    if (w_left <= 0 || w_right <= 0)
                    {
                        final_leaves.push_back(rect);
                        continue;
                    }
                    next_frontier.emplace_back(rect.x, rect.y, w_left, rect.height);
                    next_frontier.emplace_back(rect.x + w_left, rect.y, w_right, rect.height);
                }
                else
                {
                    const int h_top = rect.height / 2;
                    const int h_bottom = rect.height - h_top;
                    if (h_top <= 0 || h_bottom <= 0)
                    {
                        final_leaves.push_back(rect);
                        continue;
                    }
                    next_frontier.emplace_back(rect.x, rect.y, rect.width, h_top);
                    next_frontier.emplace_back(rect.x, rect.y + h_top, rect.width, h_bottom);
                }
                leaf_count += 1;
                level_split_happened = true;
                if (leaf_count >= leaf_limit)
                {
                    limit_reached = true;
                }
            }
            else
            {
                final_leaves.push_back(rect);
                limit_reached = true;
            }
        }

        if (!level_split_happened)
        {
            break;
        }

        if (limit_reached)
        {
            final_leaves.insert(final_leaves.end(), next_frontier.begin(), next_frontier.end());
            break;
        }

        frontier = std::move(next_frontier);
    }

    return final_leaves;
}

std::vector<cv::Rect> buildTreeLeavesLevelwise(const cv::Mat& edge_map,
                                               int max_leaves,
                                               const cv::Mat& covered_mask,
                                               const std::string& tree_type,
                                               double max_aspect_ratio,
                                               int min_leaf_size)
{
    std::string normalized = tree_type;
    std::transform(normalized.begin(), normalized.end(), normalized.begin(),
                   [](unsigned char c){ return static_cast<char>(std::tolower(c)); });
    if (normalized == "kdtree" || normalized == "kd_tree" || normalized == "kd-tree")
    {
        return buildKdTreeLeavesLevelwise(edge_map, max_leaves, covered_mask, max_aspect_ratio, min_leaf_size);
    }
    return buildQuadtreeLeavesLevelwise(edge_map, max_leaves, covered_mask, min_leaf_size);
}

cv::Mat renderQuadtreeOverlay(const cv::Mat& rgb_u8,
                              const cv::Mat& edge_map,
                              const cv::Scalar& box_color,
                              int max_leaves,
                              const cv::Mat& covered_mask,
                              const std::string& tree_type,
                              double max_aspect_ratio,
                              int min_leaf_size,
                              int& leaf_count)
{
    cv::Mat overlay = rgb_u8.clone();
    std::vector<cv::Rect> leaves = buildTreeLeavesLevelwise(edge_map,
                                                            max_leaves,
                                                            covered_mask,
                                                            tree_type,
                                                            max_aspect_ratio,
                                                            min_leaf_size);
    leaf_count = static_cast<int>(leaves.size());

    cv::Mat boundary_mask = cv::Mat::zeros(edge_map.rows, edge_map.cols, CV_8U);
    // Draw outer top and left borders once.
    if (edge_map.cols > 0)
    {
        boundary_mask.row(0).setTo(255);
    }
    if (edge_map.rows > 0)
    {
        boundary_mask.col(0).setTo(255);
    }

    // Draw only right and bottom edges per leaf to avoid double-thick shared boundaries.
    for (const auto& rect : leaves)
    {
        const int x0 = rect.x;
        const int y0 = rect.y;
        const int x1 = rect.x + rect.width - 1;
        const int y1 = rect.y + rect.height - 1;
        if (x1 >= x0 && y1 >= y0)
        {
            boundary_mask(cv::Range(y0, y1 + 1), cv::Range(x1, x1 + 1)).setTo(255);
            boundary_mask(cv::Range(y1, y1 + 1), cv::Range(x0, x1 + 1)).setTo(255);
        }
    }

    overlay.setTo(box_color, boundary_mask);
    return overlay;
}

cv::Mat renderTreeFilteredOverlay(const cv::Mat& rgb_u8,
                                  const std::vector<cv::Rect>& leaves,
                                  const cv::Mat& covered_mask,
                                  const cv::Scalar& used_color,
                                  const cv::Scalar& filtered_color)
{
    cv::Mat overlay = rgb_u8.clone();

    for (const auto& rect : leaves)
    {
        if (rect.width <= 0 || rect.height <= 0) continue;

        const cv::Scalar color = isRectFullyCovered(rect, covered_mask) ? filtered_color : used_color;
        const int x0 = rect.x;
        const int y0 = rect.y;
        const int x1 = rect.x + rect.width - 1;
        const int y1 = rect.y + rect.height - 1;
        if (x1 < x0 || y1 < y0) continue;

        // Match tree-output style: 1-pixel borders. Draw right/bottom for each leaf
        // and top/left only on the global image boundary to avoid double-thick lines.
        cv::line(overlay, cv::Point(x1, y0), cv::Point(x1, y1), color, 1, cv::LINE_8);
        cv::line(overlay, cv::Point(x0, y1), cv::Point(x1, y1), color, 1, cv::LINE_8);
        if (y0 == 0)
        {
            cv::line(overlay, cv::Point(x0, y0), cv::Point(x1, y0), color, 1, cv::LINE_8);
        }
        if (x0 == 0)
        {
            cv::line(overlay, cv::Point(x0, y0), cv::Point(x0, y1), color, 1, cv::LINE_8);
        }
    }

    return overlay;
}

void Dataset::addFrame(Frame& cur_frame)
{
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

    /// pose
    Eigen::Quaterniond q_wc;
    Eigen::Vector3d t_wc;
    tf::quaternionMsgToEigen(cur_frame.pose_msg->pose.orientation, q_wc);
    tf::pointMsgToEigen(cur_frame.pose_msg->pose.position, t_wc);
    R_wc_.push_back(q_wc.toRotationMatrix());
    t_wc_.push_back(t_wc);

    /// train & test
    int width = image_rgb.cols, height = image_rgb.rows;
    const bool keyframe_candidate = ((all_frame_num_ + 1) % select_every_k_frame_ == 0);
    const bool is_selected_keyframe = keyframe_candidate && (!process_only_selected_frame_ || selected_frame_number_ < 0 || all_frame_num_ == selected_frame_number_);
    if (is_selected_keyframe)
    {
        is_keyframe_current_ = true;
        std::shared_ptr<Camera> cam = std::make_shared<Camera>();

        std::stringstream frame_id_ss;
        frame_id_ss << std::setw(6) << std::setfill('0') << all_frame_num_;
        const std::string frame_id = frame_id_ss.str();
        cv::Mat depth_for_edges;
        cv::Mat rgb_edges;
        cv::Mat depth_edges;
        cv::Mat rgb_u8_for_overlay;
        image_rgb.convertTo(rgb_u8_for_overlay, CV_8UC3, 255.0);

        if (!rgb_edge_output_dir_.empty())
        {
            cv::Mat rgb_gray;
            cv::cvtColor(rgb_u8_for_overlay, rgb_gray, cv::COLOR_RGB2GRAY);
            cv::Canny(rgb_gray, rgb_edges, rgb_edge_canny_low_, rgb_edge_canny_high_);
            const std::string rgb_edge_path = (fs::path(rgb_edge_output_dir_) /
                                               fs::path("rgb_edge_" + frame_id + ".png")).string();
            cv::imwrite(rgb_edge_path, rgb_edges);
        }
        else
        {
            cv::Mat rgb_gray;
            cv::cvtColor(rgb_u8_for_overlay, rgb_gray, cv::COLOR_RGB2GRAY);
            cv::Canny(rgb_gray, rgb_edges, rgb_edge_canny_low_, rgb_edge_canny_high_);
        }

        if (depth_completion_)
        {
            cv::Mat completed_depth;  // metric float32
            completed_depth = depth_completer_.complete(image_rgb, depth_map);
            depth_for_edges = completed_depth;

            if (!depth_output_dir_.empty())
            {
                cv::Mat completed_depth_mm;
                completed_depth.convertTo(completed_depth_mm, CV_16U, 1000.0);
                std::stringstream depth_name_ss;
                depth_name_ss << std::setw(6) << std::setfill('0') << all_frame_num_;
                std::string depth_path = (fs::path(depth_output_dir_) /
                                          fs::path("spnet_depth_" + depth_name_ss.str() + ".png")).string();
                cv::imwrite(depth_path, completed_depth_mm);
                
                // Also save original Coco-LIC depth in the same format
                cv::Mat coco_depth_mm;
                depth_map.convertTo(coco_depth_mm, CV_16U, 1000.0);
                std::string coco_depth_path = (fs::path(depth_output_dir_) /
                                               fs::path("coco_depth_" + depth_name_ss.str() + ".png")).string();
                cv::imwrite(coco_depth_path, coco_depth_mm);

                // --- Save RGB (colorized) visualizations for human viewing ---
                const cv::Mat coco_valid_mask = (depth_map > 0);

                // SPNet completed depth visualization
                {
                    cv::Mat valid_mask = (completed_depth > 0);
                    double minVal, maxVal;
                    if (cv::countNonZero(valid_mask) > 0)
                    {
                        cv::minMaxLoc(completed_depth, &minVal, &maxVal, nullptr, nullptr, valid_mask);
                        if (maxVal > minVal)
                        {
                            cv::Mat vis = completed_depth.clone();
                            vis.setTo(0, ~valid_mask);
                            vis = vis - static_cast<float>(minVal);
                            vis = vis / static_cast<float>(maxVal - minVal);
                            vis = vis * 255.0f;
                            cv::Mat vis_u8;
                            vis.convertTo(vis_u8, CV_8U);
                            cv::applyColorMap(vis_u8, vis_u8, cv::COLORMAP_JET);
                            vis_u8.setTo(cv::Scalar(0, 0, 0), ~valid_mask);
                            std::string spnet_rgb_path = (fs::path(depth_output_dir_) /
                                                          fs::path("spnet_depth_rgb_" + depth_name_ss.str() + ".png")).string();
                            cv::imwrite(spnet_rgb_path, vis_u8);
                        }
                    }
                }

                // Coco-LIC original depth visualization (holes remain black)
                {
                    if (cv::countNonZero(coco_valid_mask) > 0)
                    {
                        double cmin, cmax;
                        cv::minMaxLoc(depth_map, &cmin, &cmax, nullptr, nullptr, coco_valid_mask);
                        if (cmax > cmin)
                        {
                            cv::Mat vis = depth_map.clone();
                            vis.setTo(0, ~coco_valid_mask);
                            vis = vis - static_cast<float>(cmin);
                            vis = vis / static_cast<float>(cmax - cmin);
                            vis = vis * 255.0f;
                            cv::Mat vis_u8;
                            vis.convertTo(vis_u8, CV_8U);
                            cv::applyColorMap(vis_u8, vis_u8, cv::COLORMAP_JET);
                            vis_u8.setTo(cv::Scalar(0, 0, 0), ~coco_valid_mask);
                            std::string coco_rgb_path = (fs::path(depth_output_dir_) /
                                                         fs::path("coco_depth_rgb_" + depth_name_ss.str() + ".png")).string();
                            cv::imwrite(coco_rgb_path, vis_u8);
                        }
                    }
                }
            }

            cv::Mat mask_known = depth_map > 0;  // 0/255 uint8
            cv::Mat completed_depth_known;
            completed_depth.copyTo(completed_depth_known, mask_known);
            cv::Mat depth_difference = completed_depth_known - depth_map;
            double mean_depth_difference = cv::mean(depth_difference, mask_known)[0];

            if (std::abs(mean_depth_difference) >= 0.1)
            {
                // std::cout << "[bef vs aft diff]: " << mean_depth_difference << " m" << std::endl;
            }
        }

        if (!rgb_only_edge_map_ && !depth_edge_output_dir_.empty() && !depth_for_edges.empty())
        {
            cv::Mat depth_clean = depth_for_edges.clone();
            cv::patchNaNs(depth_clean, 0.0f);
            cv::Mat valid_mask = depth_clean > 0;
            cv::Mat depth_u8 = cv::Mat::zeros(depth_clean.size(), CV_8U);
            if (cv::countNonZero(valid_mask) > 0)
            {
                double min_depth = 0.0;
                double max_depth = 0.0;
                cv::minMaxLoc(depth_clean, &min_depth, &max_depth, nullptr, nullptr, valid_mask);
                if (max_depth > min_depth)
                {
                    cv::Mat depth_norm;
                    depth_clean.convertTo(depth_norm,
                                          CV_32F,
                                          255.0 / (max_depth - min_depth),
                                          -min_depth * 255.0 / (max_depth - min_depth));
                    cv::Mat invalid_mask;
                    cv::bitwise_not(valid_mask, invalid_mask);
                    depth_norm.setTo(0.0f, invalid_mask);
                    depth_norm.convertTo(depth_u8, CV_8U);
                }
            }

            cv::Canny(depth_u8, depth_edges, depth_edge_canny_low_, depth_edge_canny_high_);
            const std::string depth_edge_path = (fs::path(depth_edge_output_dir_) /
                                                 fs::path("depth_edge_" + frame_id + ".png")).string();
            cv::imwrite(depth_edge_path, depth_edges);
        }
        else if (!rgb_only_edge_map_ && !depth_for_edges.empty())
        {
            cv::Mat depth_clean = depth_for_edges.clone();
            cv::patchNaNs(depth_clean, 0.0f);
            cv::Mat valid_mask = depth_clean > 0;
            cv::Mat depth_u8 = cv::Mat::zeros(depth_clean.size(), CV_8U);
            if (cv::countNonZero(valid_mask) > 0)
            {
                double min_depth = 0.0;
                double max_depth = 0.0;
                cv::minMaxLoc(depth_clean, &min_depth, &max_depth, nullptr, nullptr, valid_mask);
                if (max_depth > min_depth)
                {
                    cv::Mat depth_norm;
                    depth_clean.convertTo(depth_norm,
                                          CV_32F,
                                          255.0 / (max_depth - min_depth),
                                          -min_depth * 255.0 / (max_depth - min_depth));
                    cv::Mat invalid_mask;
                    cv::bitwise_not(valid_mask, invalid_mask);
                    depth_norm.setTo(0.0f, invalid_mask);
                    depth_norm.convertTo(depth_u8, CV_8U);
                }
            }
            cv::Canny(depth_u8, depth_edges, depth_edge_canny_low_, depth_edge_canny_high_);
        }

        cv::Mat quadtree_edge_map;
        cv::Mat coverage_mask_for_quadtree;
        if (!current_coverage_mask_.empty())
        {
            current_coverage_mask_.copyTo(coverage_mask_for_quadtree);
        }
        // Configure rectangle coverage fraction for tree splitting (default 1.0)
        setRectCoverageFraction(this->coverage_rect_threshold_);
        if (rgb_only_edge_map_)
        {
            quadtree_edge_map = rgb_edges;
        }
        else if (!rgb_edges.empty() && !depth_edges.empty())
        {
            cv::bitwise_or(rgb_edges, depth_edges, quadtree_edge_map);
        }
        else if (!rgb_edges.empty())
        {
            quadtree_edge_map = rgb_edges;
        }
        else
        {
            quadtree_edge_map = depth_edges;
        }

        const cv::Mat& depth_reference = !depth_for_edges.empty() ? depth_for_edges : depth_map;

        NormalMapData normal_map_data;
        const bool need_normal_map = orient_gaussians_with_normals_;
        if (!depth_reference.empty() && need_normal_map)
        {
            normal_map_data = computeNormalMapDataFromDepth(depth_reference, fx_, fy_, cx_, cy_);
        }

        if (!normal_output_dir_.empty() && !normal_map_data.normal_vis.empty())
        {
            const std::string normal_path = (fs::path(normal_output_dir_) /
                                             fs::path("normal_" + frame_id + ".png")).string();
            cv::imwrite(normal_path, normal_map_data.normal_vis);
        }

        auto tree_build_start = std::chrono::steady_clock::now();
        std::vector<cv::Rect> quadtree_leaves = buildTreeLeavesLevelwise(quadtree_edge_map,
                          tree_max_leaves_,
                          coverage_mask_for_quadtree,
                          tree_type_,
                          tree_max_aspect_ratio_,
                          this->tree_min_leaf_size_);
        auto tree_build_end = std::chrono::steady_clock::now();
        const double tree_build_dt =
            std::chrono::duration_cast<std::chrono::duration<double>>(tree_build_end - tree_build_start).count();
        t_tree_build_ += tree_build_dt;
        t_tree_total_ += tree_build_dt;
        for (const auto& leaf : quadtree_leaves)
        {
            if (isRectFullyCovered(leaf, coverage_mask_for_quadtree))
            {
                continue;
            }

            int u = leaf.x + leaf.width / 2;
            int v = leaf.y + leaf.height / 2;
            u = std::clamp(u, 0, width - 1);
            v = std::clamp(v, 0, height - 1);

            float depth = depth_reference.at<float>(v, u);
            if (!(depth > 0))
            {
                depth = depth_map.at<float>(v, u);
            }
            if (!(depth > 0))
            {
                continue;
            }

            cv::Vec3f color = image_rgb.at<cv::Vec3f>(v, u);
            Eigen::Vector3d eigen_color(color[0], color[1], color[2]);
            Eigen::Vector3d cam_point((u - cx_) * depth / fx_,
                                      (v - cy_) * depth / fy_,
                                      depth);
            Eigen::Vector3d world_point = q_wc * cam_point + t_wc;

            Eigen::Vector3d world_normal = q_wc * Eigen::Vector3d::UnitZ();
            if (orient_gaussians_with_normals_ && !normal_map_data.valid_mask.empty() &&
                normal_map_data.valid_mask.at<std::uint8_t>(v, u) > 0)
            {
                const cv::Vec3f n_cam_cv = normal_map_data.normals_cam.at<cv::Vec3f>(v, u);
                const Eigen::Vector3d n_cam(n_cam_cv[0], n_cam_cv[1], n_cam_cv[2]);
                const Eigen::Vector3d n_world = q_wc * n_cam;
                if (n_world.norm() > 1e-8)
                {
                    world_normal = n_world.normalized();
                }
            }

            pointcloud_.emplace_back(world_point);
            pointcolor_.emplace_back(eigen_color);
            pointnormal_.emplace_back(world_normal);
            pointleaf_size_.emplace_back(static_cast<double>(leaf.width), static_cast<double>(leaf.height));
            pointdepth_.emplace_back(depth);
            pointsource_.emplace_back(POINT_SOURCE_DEPTH_COMPLETION);
            pointweight_.push_back(1.0f);
        }

        if (!combined_edge_output_dir_.empty() && !quadtree_edge_map.empty())
        {
            cv::Mat combined_edges = quadtree_edge_map;
            const std::string combined_edge_path = (fs::path(combined_edge_output_dir_) /
                                                    fs::path("combined_edge_" + frame_id + ".png")).string();
            cv::imwrite(combined_edge_path, combined_edges);

            if (!combined_tree_output_dir_.empty())
            {
                auto tree_overlay_start = std::chrono::steady_clock::now();
                int combined_leaf_count = 0;
                cv::Mat overlay_combined = renderQuadtreeOverlay(rgb_u8_for_overlay,
                                                                 combined_edges,
                                                                 cv::Scalar(255, 255, 0),
                                                                 tree_max_leaves_,
                                                                 coverage_mask_for_quadtree,
                                                                 tree_type_,
                                                                 tree_max_aspect_ratio_,
                                                                 this->tree_min_leaf_size_,
                                                                 combined_leaf_count);
                auto tree_overlay_end = std::chrono::steady_clock::now();
                const double tree_overlay_dt = std::chrono::duration_cast<std::chrono::duration<double>>(
                    tree_overlay_end - tree_overlay_start).count();
                t_tree_overlay_ += tree_overlay_dt;
                t_tree_total_ += tree_overlay_dt;
                const std::string combined_tree_path = (fs::path(combined_tree_output_dir_) /
                                                        fs::path("tree_combined_" + frame_id + "_leaves-" + std::to_string(combined_leaf_count) + ".png")).string();
                cv::imwrite(combined_tree_path, overlay_combined);
                // also write filtered/used leaves overlay (red = filtered out, green = used)
                cv::Mat filtered_overlay_combined = renderTreeFilteredOverlay(rgb_u8_for_overlay,
                                                                              quadtree_leaves,
                                                                              coverage_mask_for_quadtree,
                                                                              cv::Scalar(0, 255, 0),
                                                                              cv::Scalar(0, 0, 255));
                const std::string combined_filtered_path = (fs::path(combined_tree_output_dir_) /
                                                            fs::path("tree_combined_filtered_" + frame_id + "_leaves-" + std::to_string(quadtree_leaves.size()) + ".png")).string();
                cv::imwrite(combined_filtered_path, filtered_overlay_combined);
            }
        }

        if (!rgb_tree_output_dir_.empty() && !rgb_edges.empty())
        {
            auto tree_overlay_start = std::chrono::steady_clock::now();
            int rgb_leaf_count = 0;
            cv::Mat overlay_rgb = renderQuadtreeOverlay(rgb_u8_for_overlay,
                                                        rgb_edges,
                                                        cv::Scalar(0, 0, 255),
                                                        tree_max_leaves_,
                                                        coverage_mask_for_quadtree,
                                                        tree_type_,
                                                        tree_max_aspect_ratio_,
                                                        this->tree_min_leaf_size_,
                                                        rgb_leaf_count);
            auto tree_overlay_end = std::chrono::steady_clock::now();
            const double tree_overlay_dt = std::chrono::duration_cast<std::chrono::duration<double>>(
                tree_overlay_end - tree_overlay_start).count();
            t_tree_overlay_ += tree_overlay_dt;
            t_tree_total_ += tree_overlay_dt;
            const std::string rgb_tree_path = (fs::path(rgb_tree_output_dir_) /
                                               fs::path("tree_rgb_" + frame_id + "_leaves-" + std::to_string(rgb_leaf_count) + ".png")).string();
            cv::imwrite(rgb_tree_path, overlay_rgb);
                // filtered overlay for RGB trees
                cv::Mat filtered_overlay_rgb = renderTreeFilteredOverlay(rgb_u8_for_overlay,
                                                                                            quadtree_leaves,
                                                                                            coverage_mask_for_quadtree,
                                                                                            cv::Scalar(0, 255, 0),
                                                                                            cv::Scalar(0, 0, 255));
                const std::string rgb_filtered_path = (fs::path(rgb_tree_output_dir_) /
                                                                    fs::path("tree_rgb_filtered_" + frame_id + "_leaves-" + std::to_string(quadtree_leaves.size()) + ".png")).string();
                cv::imwrite(rgb_filtered_path, filtered_overlay_rgb);
        }

        if (!depth_tree_output_dir_.empty() && !depth_edges.empty())
        {
            auto tree_overlay_start = std::chrono::steady_clock::now();
            int depth_leaf_count = 0;
            cv::Mat overlay_depth = renderQuadtreeOverlay(rgb_u8_for_overlay,
                                                          depth_edges,
                                                          cv::Scalar(0, 255, 0),
                                                          tree_max_leaves_,
                                                          coverage_mask_for_quadtree,
                                                          tree_type_,
                                                          tree_max_aspect_ratio_,
                                                          this->tree_min_leaf_size_,
                                                          depth_leaf_count);
            auto tree_overlay_end = std::chrono::steady_clock::now();
            const double tree_overlay_dt = std::chrono::duration_cast<std::chrono::duration<double>>(
                tree_overlay_end - tree_overlay_start).count();
            t_tree_overlay_ += tree_overlay_dt;
            t_tree_total_ += tree_overlay_dt;
            const std::string depth_tree_path = (fs::path(depth_tree_output_dir_) /
                                                 fs::path("tree_depth_" + frame_id + "_leaves-" + std::to_string(depth_leaf_count) + ".png")).string();
            cv::imwrite(depth_tree_path, overlay_depth);
                // filtered overlay for depth trees
                cv::Mat filtered_overlay_depth = renderTreeFilteredOverlay(rgb_u8_for_overlay,
                                                                                              quadtree_leaves,
                                                                                              coverage_mask_for_quadtree,
                                                                                              cv::Scalar(0, 255, 0),
                                                                                              cv::Scalar(0, 0, 255));
                const std::string depth_filtered_path = (fs::path(depth_tree_output_dir_) /
                                                                      fs::path("tree_depth_filtered_" + frame_id + "_leaves-" + std::to_string(quadtree_leaves.size()) + ".png")).string();
                cv::imwrite(depth_filtered_path, filtered_overlay_depth);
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
    clearCurrentCoverageMask();
}

GaussianModel::GaussianModel(const Params& prm)
{
    sh_degree_ = prm.sh_degree;
    white_background_ = prm.white_background;
    random_background_ = prm.random_background;
    convert_SHs_python_ = prm.convert_SHs_python;
    compute_cov3D_python_ = prm.compute_cov3D_python;
    lambda_erank_ = prm.lambda_erank;
    initial_opacity_ = prm.initial_opacity;
    splat_scale_multiplier_ = prm.splat_scale_multiplier;

    position_lr_ = prm.position_lr;
    feature_lr_ = prm.feature_lr;
    opacity_lr_ = prm.opacity_lr;
    scaling_lr_ = prm.scaling_lr;
    rotation_lr_ = prm.rotation_lr;
    lambda_dssim_ = prm.lambda_dssim;
    optimize_depth_ = prm.optimize_depth;
    lambda_depth_ = prm.lambda_depth;
    iteration_decay_ = prm.iteration_decay;
    optimization_max_iters_ = prm.optimization_max_iters;
    save_snapshot_images_ = prm.save_snapshot_images;

    apply_exposure_ = prm.apply_exposure;
    exposure_lr_ = prm.exposure_lr;
    skybox_points_num_ = prm.skybox_points_num;
    skybox_radius_ = prm.skybox_radius;
    coverage_alpha_threshold_ = prm.coverage_alpha_threshold;
    orient_gaussians_with_normals_ = prm.orient_gaussians_with_normals;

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
    t_snapshot_ = 0;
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
    int total_num = static_cast<int>(dataset->pointcloud_.size());
    assert(total_num > 0);
    assert(dataset->pointsource_.size() == dataset->pointcloud_.size());
    assert(dataset->pointweight_.size() == dataset->pointcloud_.size());
    assert(dataset->pointleaf_size_.size() == dataset->pointcloud_.size());
    assert(dataset->pointnormal_.size() == dataset->pointcloud_.size());

    std::vector<int> foreground_indices;
    foreground_indices.reserve(total_num);
    uint64_t skipped_background = 0;
    for (int i = 0; i < total_num; ++i)
    {
        if (dataset->pointsource_[i] == POINT_SOURCE_BACKGROUND)
        {
            ++skipped_background;
            continue;
        }
        foreground_indices.push_back(i);
    }

    int num = static_cast<int>(foreground_indices.size());
    assert(num > 0);
    torch::Tensor fused_point_cloud = torch::zeros({num, 3}, torch::kFloat32).cuda();  // (n, 3)
    int deg_2 = (sh_degree_ + 1) * (sh_degree_ + 1);
    torch::Tensor features = torch::zeros({num, 3, deg_2}, torch::kFloat32).cuda();  // (n, 3, 16)
    torch::Tensor scales = torch::zeros({num, 3}, torch::kFloat32).cuda();
    std::vector<float> float_rots(static_cast<size_t>(num) * 4, 0.0f);

    uint64_t init_from_lidar = 0;
    uint64_t init_from_depth = 0;
    for (int i = 0; i < num; ++i)
    {
        int idx = foreground_indices[i];
        auto& pt_w = dataset->pointcloud_[idx];
        auto& color = dataset->pointcolor_[idx];
        auto& leaf_size = dataset->pointleaf_size_[idx];
        if (dataset->pointsource_[idx] == POINT_SOURCE_DEPTH_COMPLETION) ++init_from_depth;
        else ++init_from_lidar;
        fused_point_cloud.index({i, 0}) = pt_w.x();
        fused_point_cloud.index({i, 1}) = pt_w.y();
        fused_point_cloud.index({i, 2}) = pt_w.z();
        features.index({i, 0, 0}) = RGB2SH(color.x());
        features.index({i, 1, 0}) = RGB2SH(color.y());
        features.index({i, 2, 0}) = RGB2SH(color.z());

        double d = dataset->pointdepth_[idx];
        double scale_x = splat_scale_multiplier_ * d * (leaf_size.y() / 2.0) / dataset->fx_;
        double scale_y = splat_scale_multiplier_ * d * (leaf_size.x() / 2.0) / dataset->fy_;
        double scale_z = 0.5 * (scale_x + scale_y);
        scales.index({i, 0}) = std::log(std::max(scale_x, 1e-8));
        scales.index({i, 1}) = std::log(std::max(scale_y, 1e-8));
        scales.index({i, 2}) = std::log(std::max(scale_z, 1e-8));

        float_rots[4 * static_cast<size_t>(i) + 0] = 1.0f;
        if (orient_gaussians_with_normals_)
        {
            Eigen::Vector4f quat_wxyz;
            if (quaternionFromZAxisToNormal(dataset->pointnormal_[idx], quat_wxyz))
            {
                float_rots[4 * static_cast<size_t>(i) + 0] = quat_wxyz[0];
                float_rots[4 * static_cast<size_t>(i) + 1] = quat_wxyz[1];
                float_rots[4 * static_cast<size_t>(i) + 2] = quat_wxyz[2];
                float_rots[4 * static_cast<size_t>(i) + 3] = quat_wxyz[3];
            }
        }
    }
    torch::Tensor rots = torch::from_blob(float_rots.data(), {num, 4}, torch::kFloat32).clone().cuda();
    torch::Tensor opacities = general_utils::inverse_sigmoid(initial_opacity_ * torch::ones({num, 1}, torch::kFloat32).cuda());  // (n, 1)

    /// background splats (skybox) are disabled to keep only LIC foreground gaussians
    const bool include_background_splats = false;
    int active_background_splats = 0;
    if (include_background_splats && skybox_points_num_ > 0)
    {
        int num = skybox_points_num_;
        active_background_splats = num;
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
    skybox_points_num_ = active_background_splats;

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
              << ", Depth: " << init_from_depth
              << ", Background filtered: " << skipped_background << "]";

    inserted_from_lidar_ += init_from_lidar;
    inserted_from_depth_completion_ += init_from_depth;

    dataset->pointcloud_.clear();
    dataset->pointcolor_.clear();
    dataset->pointnormal_.clear();
    dataset->pointleaf_size_.clear();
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

    if (!dataset->coverage_output_dir_.empty())
    {
        const float alpha_threshold = static_cast<float>(pc->coverage_alpha_threshold_);
        const auto covered_mask_tensor = rendered_alpha
            .gt(alpha_threshold)
            .to(torch::kUInt8)
            .mul(255)
            .contiguous()
            .to(torch::kCPU);

        const int H = viewpoint_cam->image_height_;
        const int W = viewpoint_cam->image_width_;
        cv::Mat covered_mask(H, W, CV_8U);
        std::memcpy(covered_mask.data,
                    covered_mask_tensor.data_ptr<uint8_t>(),
                    static_cast<size_t>(H * W));

        cv::Mat coverage_bgr(H, W, CV_8UC3, cv::Scalar(0, 0, 255));
        coverage_bgr.setTo(cv::Scalar(0, 0, 0), covered_mask);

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

    int n = dataset->pointcloud_.size();
    assert(dataset->pointsource_.size() == dataset->pointcloud_.size());
    assert(dataset->pointweight_.size() == dataset->pointcloud_.size());
    assert(dataset->pointleaf_size_.size() == dataset->pointcloud_.size());
    assert(dataset->pointnormal_.size() == dataset->pointcloud_.size());
    std::vector<float> float_point(n * 3);
    std::vector<float> float_color(n * 3);
    std::vector<float> float_normal(n * 3);
    std::vector<float> float_leaf_size(n * 2);
    for (size_t i = 0; i < n; ++i) 
    {
        float_point[3 * i + 0] = static_cast<float>(dataset->pointcloud_[i][0]);
        float_point[3 * i + 1] = static_cast<float>(dataset->pointcloud_[i][1]);
        float_point[3 * i + 2] = static_cast<float>(dataset->pointcloud_[i][2]);
        float_color[3 * i + 0] = static_cast<float>(dataset->pointcolor_[i][0]);
        float_color[3 * i + 1] = static_cast<float>(dataset->pointcolor_[i][1]);
        float_color[3 * i + 2] = static_cast<float>(dataset->pointcolor_[i][2]);
        float_normal[3 * i + 0] = static_cast<float>(dataset->pointnormal_[i][0]);
        float_normal[3 * i + 1] = static_cast<float>(dataset->pointnormal_[i][1]);
        float_normal[3 * i + 2] = static_cast<float>(dataset->pointnormal_[i][2]);
        float_leaf_size[2 * i + 0] = static_cast<float>(dataset->pointleaf_size_[i][0]);
        float_leaf_size[2 * i + 1] = static_cast<float>(dataset->pointleaf_size_[i][1]);
    }
    torch::Tensor points = torch::from_blob(float_point.data(), {n, 3}).to(torch::kFloat32).cuda();
    torch::Tensor colors = torch::from_blob(float_color.data(), {n, 3}).to(torch::kFloat32).cuda();
    torch::Tensor normals_world = torch::from_blob(float_normal.data(), {n, 3}).to(torch::kFloat32).cuda();
    torch::Tensor depths_in_rsp_frame = torch::from_blob(dataset->pointdepth_.data(), {n}).to(torch::kFloat32).cuda();
    torch::Tensor point_sources = torch::from_blob(dataset->pointsource_.data(), {n}, torch::kUInt8).to(torch::kCUDA);
    torch::Tensor point_weights = torch::from_blob(dataset->pointweight_.data(), {n}).to(torch::kFloat32).cuda();
    torch::Tensor leaf_sizes = torch::from_blob(float_leaf_size.data(), {n, 2}).to(torch::kFloat32).cuda();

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
    auto filtered_normals_world = normals_world.index_select(0, keep_indices_tensor);
    auto filtered_depths_in_rsp_frame = depths_in_rsp_frame.index_select(0, keep_indices_tensor);
    auto filtered_pixels = pixels.index_select(0, keep_indices_tensor);
    auto filtered_sources = point_sources.index_select(0, keep_indices_tensor);
    auto filtered_weights = point_weights.index_select(0, keep_indices_tensor);
    auto filtered_leaf_sizes = leaf_sizes.index_select(0, keep_indices_tensor);

    int H = viewpoint_cam->image_height_, W = viewpoint_cam->image_width_;
    auto filter = [H, W, &rendered_alpha](const torch::Tensor& points,
                                        const torch::Tensor& colors,
                                        const torch::Tensor& normals_world,
                                        const torch::Tensor& depths_in_rsp_frame,
                                        const torch::Tensor& pixels,
                                        const torch::Tensor& sources,
                                        const torch::Tensor& weights,
                                        const torch::Tensor& leaf_sizes)
    {
        auto in_image = (pixels.index({torch::indexing::Slice(), 0}) >= 0) & 
                        (pixels.index({torch::indexing::Slice(), 0}) < W) &
                        (pixels.index({torch::indexing::Slice(), 1}) >= 0) & 
                        (pixels.index({torch::indexing::Slice(), 1}) < H);  // (n) bool
        
        auto positive_depth = depths_in_rsp_frame > 0;

        auto x_coords = pixels.index({torch::indexing::Slice(), 0}).clamp(0, W - 1);
        auto y_coords = pixels.index({torch::indexing::Slice(), 1}).clamp(0, H - 1);
        auto opaque = rendered_alpha.index({y_coords, x_coords}) < 0.99;  // (n) bool
        auto foreground_only = sources.ne(POINT_SOURCE_BACKGROUND);

        auto valid_flag = torch::logical_and(torch::logical_and(torch::logical_and(in_image, positive_depth), opaque), foreground_only);
        auto filtered_points = points.index({valid_flag, torch::indexing::Slice()});
        auto filtered_colors = colors.index({valid_flag, torch::indexing::Slice()});
        auto filtered_normals = normals_world.index({valid_flag, torch::indexing::Slice()});
        auto filtered_depths = depths_in_rsp_frame.index({valid_flag});
        auto filtered_sources = sources.index({valid_flag});
        auto filtered_weights = weights.index({valid_flag});
        auto filtered_leaf_sizes = leaf_sizes.index({valid_flag, torch::indexing::Slice()});
        return std::make_tuple(filtered_points, filtered_colors, filtered_normals, filtered_depths, filtered_sources, filtered_weights, filtered_leaf_sizes);
    };

    // auto filtered_pkg = filter(points, colors, depths_in_rsp_frame, pixels);
    auto filtered_pkg = filter(filtered_points,
                               filtered_colors,
                               filtered_normals_world,
                               filtered_depths_in_rsp_frame,
                               filtered_pixels,
                               filtered_sources,
                               filtered_weights,
                               filtered_leaf_sizes);
    
    /// densification
    torch::Tensor fused_point_cloud = std::get<0>(filtered_pkg);  // (n, 3)
    torch::Tensor fused_color = RGB2SH(std::get<1>(filtered_pkg));
    torch::Tensor fused_normals_world = std::get<2>(filtered_pkg);
    torch::Tensor fused_sources = std::get<4>(filtered_pkg);
    torch::Tensor fused_leaf_sizes = std::get<6>(filtered_pkg);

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
    torch::Tensor scale_x = pc->splat_scale_multiplier_ * std::get<3>(filtered_pkg) * (fused_leaf_sizes.index({torch::indexing::Slice(), 1}) / 2.0f) / fx;
    torch::Tensor scale_y = pc->splat_scale_multiplier_ * std::get<3>(filtered_pkg) * (fused_leaf_sizes.index({torch::indexing::Slice(), 0}) / 2.0f) / fy;
    torch::Tensor scale_z = 0.5f * (scale_x + scale_y);
    torch::Tensor scales = torch::stack({scale_x, scale_y, scale_z}, 1);
    scales = torch::log(torch::clamp_min(scales, 1e-8f));
    std::vector<float> float_rots(static_cast<size_t>(num) * 4, 0.0f);
    for (int i = 0; i < num; ++i)
    {
        float_rots[4 * static_cast<size_t>(i) + 0] = 1.0f;
    }
    if (pc->orient_gaussians_with_normals_)
    {
        torch::Tensor fused_normals_cpu = fused_normals_world.to(torch::kCPU).contiguous();
        auto normal_acc = fused_normals_cpu.accessor<float, 2>();
        for (int i = 0; i < num; ++i)
        {
            Eigen::Vector3d n_world(static_cast<double>(normal_acc[i][0]),
                                    static_cast<double>(normal_acc[i][1]),
                                    static_cast<double>(normal_acc[i][2]));
            Eigen::Vector4f quat_wxyz;
            if (quaternionFromZAxisToNormal(n_world, quat_wxyz))
            {
                float_rots[4 * static_cast<size_t>(i) + 0] = quat_wxyz[0];
                float_rots[4 * static_cast<size_t>(i) + 1] = quat_wxyz[1];
                float_rots[4 * static_cast<size_t>(i) + 2] = quat_wxyz[2];
                float_rots[4 * static_cast<size_t>(i) + 3] = quat_wxyz[3];
            }
        }
    }
    torch::Tensor rots = torch::from_blob(float_rots.data(), {num, 4}, torch::kFloat32).clone().cuda();
    torch::Tensor opacities = general_utils::inverse_sigmoid(pc->initial_opacity_ * torch::ones({num, 1}, torch::kFloat32).cuda());  // (n, 1)

    pc->densificationPostfix(fused_point_cloud, features_dc, features_rest, opacities, scales, rots);

    std::cout << std::fixed << std::setprecision(2) 
              << "\033[1;32m Insert " << double(fused_point_cloud.size(0)) / 1000 
              << "k GS" << ",\033[0m"
              << " [LiDAR: " << inserted_from_lidar
              << ", Depth: " << inserted_from_depth << "]";

    dataset->pointcloud_.clear();
    dataset->pointcolor_.clear();
    dataset->pointnormal_.clear();
    dataset->pointleaf_size_.clear();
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

double optimize(const std::shared_ptr<Dataset>& dataset,
                std::shared_ptr<GaussianModel>& pc,
                const std::string& intermediate_output_root,
                bool save_snapshot_images,
                const std::string& lpips_path)
{
    pc->t_start_ = std::chrono::steady_clock::now();
    int updated_num = 0;
    std::vector<int> opt_list;
    int max_iters = std::max(1, pc->optimization_max_iters_);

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
        int& frame_optimization_count = pc->frame_optimization_counts_[viewpoint_cam->image_name_];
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

        if (frame_optimization_count == 0)
        {
            auto snapshot_start = std::chrono::steady_clock::now();
            torch::NoGradGuard no_grad;
            auto rendered_image_snapshot = rendered_image.detach().clamp(0, 1);
            auto gt_image_snapshot = gt_image.detach().clamp(0, 1);
            double psnr = loss_utils::psnr(rendered_image_snapshot, gt_image_snapshot).mean().item<double>();
            double ssim = loss_utils::ssim(rendered_image_snapshot, gt_image_snapshot).item<double>();
            double lpips = computeLpips(rendered_image_snapshot, gt_image_snapshot, lpips_path);
            saveIntermediateSnapshot(intermediate_output_root,
                                     pc->save_snapshot_images_,
                                     viewpoint_cam,
                                     rendered_image_snapshot,
                                     gt_image_snapshot,
                                     frame_optimization_count,
                                     true,
                                     psnr,
                                     ssim,
                                     lpips);
            torch::cuda::synchronize();
            auto snapshot_end = std::chrono::steady_clock::now();
            pc->t_snapshot_ += std::chrono::duration_cast<std::chrono::duration<double>>(snapshot_end - snapshot_start).count();
        }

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

        frame_optimization_count += 1;

        if (!intermediate_output_root.empty() && shouldSaveSnapshot(frame_optimization_count))
        {
            auto snapshot_start = std::chrono::steady_clock::now();
            torch::NoGradGuard no_grad;
            auto snapshot_pkg = render(viewpoint_cam, pc, bg, pc->apply_exposure_);
            auto rendered_image_snapshot = std::get<0>(snapshot_pkg).clamp(0, 1);
            auto gt_image_snapshot = gt_image.detach().clamp(0, 1);

            double psnr = loss_utils::psnr(rendered_image_snapshot, gt_image_snapshot).mean().item<double>();
            double ssim = loss_utils::ssim(rendered_image_snapshot, gt_image_snapshot).item<double>();
            double lpips = computeLpips(rendered_image_snapshot, gt_image_snapshot, lpips_path);

            saveIntermediateSnapshot(intermediate_output_root,
                                     pc->save_snapshot_images_,
                                     viewpoint_cam,
                                     rendered_image_snapshot,
                                     gt_image_snapshot,
                                     frame_optimization_count,
                                     false,
                                     psnr,
                                     ssim,
                                     lpips);
            torch::cuda::synchronize();
            auto snapshot_end = std::chrono::steady_clock::now();
            pc->t_snapshot_ += std::chrono::duration_cast<std::chrono::duration<double>>(snapshot_end - snapshot_start).count();
        }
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