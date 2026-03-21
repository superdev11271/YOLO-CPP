#include "YoloDetect.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
inline float clampf(const float v, const float lo, const float hi) {
    return std::max(lo, std::min(hi, v));
}
}

YoloDetect::YoloDetect(const std::string& engine_path, float conf_thres, float iou_thres)
    : TrtInfer(engine_path), m_conf_threshold(conf_thres), m_iou_threshold(iou_thres)
{
    m_input_shape = getInputShape(0);
    m_output_shape = getOutputShape(0);
}
//----------------------------------------------------------------------------------------

void YoloDetect::PreProcess(const cv::Mat& img, cv::Mat& out)
{
    const int h = img.rows;
    const int w = img.cols;
    m_orig_shape = {h, w};

    // NCHW: input shape should be [N, C, H, W].
    const int input_h = m_input_shape[2];
    const int input_w = m_input_shape[3];
    const float r = std::min(static_cast<float>(input_h) / static_cast<float>(h),
                             static_cast<float>(input_w) / static_cast<float>(w));

    const int new_w = static_cast<int>(std::round(w * r));
    const int new_h = static_cast<int>(std::round(h * r));
    const float dw = (input_w - new_w) / 2.f;
    const float dh = (input_h - new_h) / 2.f;

    cv::resize(img, out, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    const int top = static_cast<int>(std::round(dh - 0.1f));
    const int bottom = static_cast<int>(std::round(dh + 0.1f));
    const int left = static_cast<int>(std::round(dw - 0.1f));
    const int right = static_cast<int>(std::round(dw + 0.1f));

    cv::copyMakeBorder(out, out, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    cv::dnn::blobFromImage(out, out, 1.0 / 255.0, cv::Size(input_w, input_h), cv::Scalar(), true, false, CV_32F);
}
//----------------------------------------------------------------------------------------

void YoloDetect::PostProcess(std::vector<DetObject>& results) {
    results.clear();

    const int out_h = m_orig_shape[0];
    const int out_w = m_orig_shape[1];
    const int input_h = m_input_shape[2];
    const int input_w = m_input_shape[3];
    
    const float gain = std::min(static_cast<float>(input_h) / static_cast<float>(out_h),
                                static_cast<float>(input_w) / static_cast<float>(out_w));
    const float pad_x = (input_w - out_w * gain) / 2.f;
    const float pad_y = (input_h - out_h * gain) / 2.f;

    const int num_channels = m_output_shape[1];
    const int num_boxes = m_output_shape[2];
    const float* output = static_cast<const float*>(getOutputData(0));
    
    std::vector<cv::Rect>   bboxes;
    std::vector<float>      scores;
    std::vector<int>        class_ids;
    
    scores.reserve(num_boxes);
    class_ids.reserve(num_boxes);
    bboxes.reserve(num_boxes);

    for (int i = 0; i < num_boxes; ++i) {
        float   max_score = 0.f;
        int     max_class = 0;
        for (int c = 4; c < num_channels; ++c) {
            float v = output[c * num_boxes + i];
            if (v > max_score) {
                max_score = v;
                max_class = c - 4;
            }
        }
        if (max_score < m_conf_threshold) continue;

        const float cx = output[0 * num_boxes + i] - pad_x;
        const float cy = output[1 * num_boxes + i] - pad_y;
        const float bw = output[2 * num_boxes + i];
        const float bh = output[3 * num_boxes + i];

        float x1    = (cx - bw / 2.f) / gain;
        float y1    = (cy - bh / 2.f) / gain;
        float x2    = x1 + bw / gain;
        float y2    = y1 +  bh / gain;

        x1 = clampf(x1, 0.f, static_cast<float>(out_w));
        y1 = clampf(y1, 0.f, static_cast<float>(out_h));
        x2 = clampf(x2, 0.f, static_cast<float>(out_w));
        y2 = clampf(y2, 0.f, static_cast<float>(out_h));

        class_ids.push_back(max_class);
        scores.push_back(max_score);
        bboxes.push_back(cv::Rect(static_cast<int>(x1),
                                  static_cast<int>(y1),
                                  static_cast<int>(x2 - x1),
                                  static_cast<int>(y2 - y1)));
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(bboxes, scores, m_conf_threshold, m_iou_threshold, indices);

    results.reserve(indices.size());
    for (int idx : indices) {
        DetObject   obj;
        obj.id      = class_ids[idx];
        obj.conf    = scores[idx];
        obj.box     = bboxes[idx];
        results.push_back(obj);
    }
}
//----------------------------------------------------------------------------------------

std::vector<DetObject> YoloDetect::predict(const cv::Mat& image) {
    std::vector<DetObject> out;
    cv::Mat blob;
    PreProcess(image, blob);
    const size_t input_size = blob.total() * blob.elemSize();
    if (!setInputData(0, blob.ptr<float>(), input_size))
        return out;
    if (!infer())
        return out;
    PostProcess(out);
    return out;
}
//----------------------------------------------------------------------------------------

cv::Mat YoloDetect::plot(const cv::Mat& image, const std::vector<DetObject>& detections) const {
    cv::Mat out = image.clone();
    cv::Scalar color(0, 255, 0);
    for (const auto& d : detections) {
        cv::rectangle(out, d.box, color, 2);
        char conf_buf[16];
        snprintf(conf_buf, sizeof(conf_buf), "%.2f", d.conf);
        std::string label = "id:" + std::to_string(d.id) + "(" + conf_buf + ")";
        int baseline = 0;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        const int pad = 4;
        int label_w = ts.width + 2 * pad;
        int label_h = ts.height + 2 * pad;
        int label_x = std::max(0, std::min(static_cast<int>(d.box.x), image.cols - label_w));
        int top_y0 = static_cast<int>(d.box.y) - label_h;
        int label_y;
        if (top_y0 >= 0)
            label_y = top_y0;
        else
            label_y = std::min(image.rows - label_h, static_cast<int>(d.box.y) + 4);
        cv::rectangle(out, cv::Point(label_x, label_y), cv::Point(label_x + label_w, label_y + label_h), color, -1);
        cv::putText(out, label, cv::Point(label_x + pad, label_y + pad + ts.height - 2), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }
    return out;
}
//----------------------------------------------------------------------------------------