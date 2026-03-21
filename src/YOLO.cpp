#include "YOLO.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {
inline float clampf(const float v, const float lo, const float hi) {
    return std::max(lo, std::min(hi, v));
}
}

YOLO::YOLO(const std::string& engine_path, float conf_thres, float iou_thres)
    : TrtInfer(engine_path), m_conf_threshold(conf_thres), m_iou_threshold(iou_thres)
{
    m_input_shape = getInputShape(0);
    m_output_shape = getOutputShape(0);
}
//----------------------------------------------------------------------------------------

void YOLO::scaleMask(const cv::Mat& mask, cv::Mat& out, int in_h, int in_w, int out_h, int out_w)
{
    const float gain = std::min(static_cast<float>(in_h) / static_cast<float>(out_h),
                                static_cast<float>(in_w) / static_cast<float>(out_w));
    const float pad_x = (in_w - out_w * gain) / 2.f;
    const float pad_y = (in_h - out_h * gain) / 2.f;
    const int px = static_cast<int>(pad_x);
    const int py = static_cast<int>(pad_y);
    const int crop_w = mask.cols - 2 * px;
    const int crop_h = mask.rows - 2 * py;
    if (crop_w <= 0 || crop_h <= 0) return;
    cv::Mat cropped = mask(cv::Rect(px, py, crop_w, crop_h)).clone();
    cv::resize(cropped, out, cv::Size(out_w, out_h), 0, 0, cv::INTER_LINEAR);
}
//----------------------------------------------------------------------------------------

void YOLO::PreProcess(const cv::Mat& img, cv::Mat& out)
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

void YOLO::PreProcessCls(const cv::Mat& image, cv::Mat& out) {
    const int input_h = m_input_shape[2];
    const int input_w = m_input_shape[3];
    const int h = image.rows;
    const int w = image.cols;
    int new_w = 0;
    int new_h = 0;
    if (w <= h) {
        new_w = input_w;
        new_h = static_cast<int>(static_cast<float>(new_w) * static_cast<float>(h) / static_cast<float>(w));
    } else {
        new_h = input_h;
        new_w = static_cast<int>(static_cast<float>(new_h) * static_cast<float>(w) / static_cast<float>(h));
    }

    cv::Mat resized;
    cv::resize(image, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    const int left = std::max(0, static_cast<int>(std::round((new_w - input_w) / 2.0)));
    const int top = std::max(0, static_cast<int>(std::round((new_h - input_h) / 2.0)));
    const cv::Rect crop_roi(left, top, input_w, input_h);
    cv::Mat crop = resized(crop_roi);
    cv::dnn::blobFromImage(crop, out, 1.0 / 255.0, cv::Size(input_w, input_h),
                                  cv::Scalar(0, 0, 0), true, false, CV_32F);
}
//----------------------------------------------------------------------------------------

void YOLO::PostProcess(std::vector<DetObject>& results) {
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

void YOLO::PostProcess(std::vector<SegObject>& results)
{
    results.clear();

    const int out_h = m_orig_shape[0];
    const int out_w = m_orig_shape[1];
    const int input_h = m_input_shape[2];
    const int input_w = m_input_shape[3];

    const float* output0 = static_cast<const float*>(getOutputData(0));
    const float* output1 = static_cast<const float*>(getOutputData(1));

    const std::vector<int> out0_shape = m_output_shape;
    const std::vector<int> out1_shape = getOutputShape(1);
    const int pred_cols = out0_shape[1];
    const int num_boxes = out0_shape[2];

    const int mask_dim = out1_shape[1];
    const int mh = out1_shape[2];
    const int mw = out1_shape[3];
    const int class_num = pred_cols - 4 - mask_dim;

    std::vector<cv::Rect2d> bboxes;
    std::vector<float>      scores_list;
    std::vector<int>        class_ids_list;
    std::vector<cv::Mat>    mask_coeffs_list;
    bboxes.reserve(num_boxes);
    scores_list.reserve(num_boxes);
    class_ids_list.reserve(num_boxes);
    mask_coeffs_list.reserve(num_boxes);

    for (int i = 0; i < num_boxes; ++i) {
        int max_cls = 0;
        float max_score = output0[4 * num_boxes + i];
        for (int k = 1; k < class_num; ++k) {
            float s = output0[(4 + k) * num_boxes + i];
            if (s > max_score) {
                max_score = s;
                max_cls =   k;
            }
        }
        if (max_score <= m_conf_threshold) continue;
        const float cx = output0[0 * num_boxes + i];
        const float cy = output0[1 * num_boxes + i];
        const float w = output0[2 * num_boxes + i];
        const float h = output0[3 * num_boxes + i];
        bboxes.push_back(cv::Rect2d(cx - w * 0.5, cy - h * 0.5, w, h));
        scores_list.push_back(max_score);
        class_ids_list.push_back(max_cls);
        cv::Mat mask_coeffs(1, mask_dim, CV_32F);
        for (int d = 0; d < mask_dim; ++d)
            mask_coeffs.at<float>(0, d) = output0[(4 + class_num + d) * num_boxes + i];
        mask_coeffs_list.push_back(mask_coeffs);
    }

    if (bboxes.empty())
        return;

    std::vector<int> indices;
    cv::dnn::NMSBoxes(bboxes, scores_list, m_conf_threshold, m_iou_threshold, indices);

    cv::Mat protos(mask_dim, mh * mw, CV_32F, const_cast<float*>(output1));  // [mask_dim, mh*mw], wraps output buffer

    const float gain = std::min(static_cast<float>(input_h) / static_cast<float>(out_h),
                                static_cast<float>(input_w) / static_cast<float>(out_w));
    const float pad_x = (input_w - out_w * gain) / 2.f;
    const float pad_y = (input_h - out_h * gain) / 2.f;

    results.reserve(indices.size());

    for (int idx : indices) {
        const cv::Rect2d& r = bboxes[idx];
        cv::Rect2f box(static_cast<float>(r.x), static_cast<float>(r.y),
                      static_cast<float>(r.width), static_cast<float>(r.height));

        cv::Mat coeff = mask_coeffs_list[idx];      // [1, mask_dim]
        cv::Mat matmul_res = coeff * protos;        // [1, mh*mw]
        cv::Mat mask_mat = matmul_res.reshape(1, mh);  // [mh, mw]
        const int x = std::max(0, static_cast<int>(box.x * mw / input_w));
        const int y = std::max(0, static_cast<int>(box.y * mh / input_h));
        const int w_box = std::min(static_cast<int>(box.width * mw / input_w), mw - x);
        const int h_box = std::min(static_cast<int>(box.height * mh / input_h), mh - y);
        cv::Mat mask_cropped;
        if (w_box > 0 && h_box > 0) {
            const cv::Rect safe_roi(x, y, w_box, h_box);
            const cv::Mat cropped = mask_mat(safe_roi);
            mask_cropped = cv::Mat::zeros(mh, mw, CV_32F);
            cropped.copyTo(mask_cropped(safe_roi));
        } else {
            mask_cropped = cv::Mat::zeros(mh, mw, CV_32F);
        }
        cv::Mat mask_input_size;
        cv::resize(mask_cropped, mask_input_size, cv::Size(input_w, input_h), 0, 0, cv::INTER_LINEAR);
        cv::Mat mask_final;
        scaleMask(mask_input_size, mask_final, input_h, input_w, out_h, out_w);

        float x1 = (box.x - pad_x) / gain;
        float y1 = (box.y - pad_y) / gain;
        float x2 = (box.x + box.width - pad_x) / gain;
        float y2 = (box.y + box.height - pad_y) / gain;
        x1 = std::max(0.f, std::min(static_cast<float>(out_w), x1));
        y1 = std::max(0.f, std::min(static_cast<float>(out_h), y1));
        x2 = std::max(0.f, std::min(static_cast<float>(out_w), x2));
        y2 = std::max(0.f, std::min(static_cast<float>(out_h), y2));
        box.x = x1;
        box.y = y1;
        box.width = x2 - x1;
        box.height = y2 - y1;

        SegObject obj;
        obj.box = cv::Rect(
            static_cast<int>(std::lround(box.x)),
            static_cast<int>(std::lround(box.y)),
            std::max(0, static_cast<int>(std::lround(box.width))),
            std::max(0, static_cast<int>(std::lround(box.height))));
        obj.mask = (mask_final > 0);
        obj.id = class_ids_list[idx];
        obj.conf = scores_list[idx];
        results.push_back(obj);
    }
}
//----------------------------------------------------------------------------------------

void YOLO::PostProcess(ClsResult& result) {
    const float* output = static_cast<const float*>(getOutputData(0));
    const int num_classes = m_output_shape.back();
    int max_class = 0;
    float max_score = output[0];
    for (int c = 1; c < num_classes; ++c) {
        if (output[c] > max_score) {
            max_score = output[c];
            max_class = c;
        }
    }
    result.conf = max_score;
    result.id = max_class;
}
//----------------------------------------------------------------------------------------

std::vector<DetObject> YOLO::detect(const cv::Mat& image) {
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

std::vector<SegObject> YOLO::segment(const cv::Mat& image) {
    std::vector<SegObject> out;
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

ClsResult YOLO::classify(const cv::Mat& image) {
    ClsResult out;
    cv::Mat blob;
    PreProcessCls(image, blob);
    const size_t input_size = blob.total() * blob.elemSize();
    if (!setInputData(0, blob.ptr<float>(), input_size))
        return out;
    if (!infer())
        return out;
    PostProcess(out);
    return out;
}
//----------------------------------------------------------------------------------------

cv::Mat YOLO::plot(const cv::Mat& image, const std::vector<DetObject>& results) const {
    cv::Mat out = image.clone();
    cv::Scalar color(0, 255, 0);
    for (const auto& d : results) {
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

cv::Mat YOLO::plot(const cv::Mat& img, const std::vector<SegObject>& results) const
{
    cv::Mat out = img.clone();
    static const cv::Scalar colors[] = {
        cv::Scalar(56, 189, 255), cv::Scalar(255, 56, 96), cv::Scalar(56, 255, 204), cv::Scalar(255, 204, 56),
        cv::Scalar(204, 56, 255), cv::Scalar(56, 96, 255), cv::Scalar(255, 56, 204), cv::Scalar(96, 255, 56)
    };
    for (size_t i = 0; i < results.size(); ++i) {
        const auto& r = results[i];
        if (!r.mask.empty() && r.mask.rows == out.rows && r.mask.cols == out.cols) {
            cv::Mat colored(out.size(), CV_8UC3, cv::Scalar(0, 0, 0));
            cv::Scalar c = colors[i % 8];
            colored.setTo(c, r.mask);
            cv::addWeighted(colored, 0.6f, out, 1.f, 0, out);
        }
    }
    for (const auto& d : results) {
        cv::rectangle(out, d.box, cv::Scalar(0, 255, 0), 2);
        char conf_buf[16];
        snprintf(conf_buf, sizeof(conf_buf), "%.2f", d.conf);
        std::string label = "id:" + std::to_string(d.id) + "(" + conf_buf + ")";
        int baseline = 0;
        cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        const int pad = 4;
        int label_w = ts.width + 2 * pad;
        int label_h = ts.height + 2 * pad;
        int label_x = std::max(0, std::min(static_cast<int>(d.box.x), out.cols - label_w));
        int top_y0 = static_cast<int>(d.box.y) - label_h;
        int label_y;
        if (top_y0 >= 0)
            label_y = top_y0;
        else
            label_y = std::min(out.rows - label_h, static_cast<int>(d.box.y) + 4);
        cv::rectangle(out, cv::Point(label_x, label_y), cv::Point(label_x + label_w, label_y + label_h), cv::Scalar(0, 255, 0), -1);
        cv::putText(out, label, cv::Point(label_x + pad, label_y + pad + ts.height - 2), cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }
    return out;
}
//----------------------------------------------------------------------------------------

cv::Mat YOLO::plot(const cv::Mat& image, const ClsResult& result) const {
    cv::Mat out = image.clone();
    char buf[64];
    snprintf(buf, sizeof(buf), "id:%d(%.3f)", result.id, result.conf);
    std::string label(buf);
    int baseline   = 0;
    double font_scale = 0.6;
    int thickness   = 2;
    cv::Size ts     = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, &baseline);
    const int pad   = 4;
    int x           = 10;
    int y           = 30;
    cv::rectangle(out, cv::Point(x, y - ts.height - baseline), cv::Point(x + ts.width + 2 * pad, y + baseline), cv::Scalar(0, 255, 0), -1);
    cv::putText(out, label, cv::Point(x + pad, y - 2), cv::FONT_HERSHEY_SIMPLEX, font_scale, cv::Scalar(0, 0, 0), thickness);
    return out;
}
//----------------------------------------------------------------------------------------
