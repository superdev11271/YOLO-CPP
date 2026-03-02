#include "YoloDetect.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

YoloDetect::YoloDetect(const std::string& engine_path, float conf_thres, float iou_thres)
    : TrtInfer(engine_path), conf_thres(conf_thres), iou_thres(iou_thres) {
    std::vector<int> shape = getInputShape(0);
    input_height    = shape[2];
    input_width     = shape[3];
}
//----------------------------------------------------------------------------------------
cv::Mat YoloDetect::preprocess(const cv::Mat& image) {
    cv::Mat img =   image.clone();
    int h       =   img.rows;
    int w       =   img.cols;
    float r     =   std::min(static_cast<float>(input_height) / h, static_cast<float>(input_width) / w);
    int new_w   =   static_cast<int>(std::round(w * r));
    int new_h   =   static_cast<int>(std::round(h * r));
    float dw    =   (input_width - new_w) / 2.f;
    float dh    =   (input_height - new_h) / 2.f;
    
    cv::resize(img, img, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);
    
    int top     =   static_cast<int>(std::round(dh - 0.1f));
    int bottom  =   static_cast<int>(std::round(dh + 0.1f));
    int left    =   static_cast<int>(std::round(dw - 0.1f));
    int right   =   static_cast<int>(std::round(dw + 0.1f));

    img_height  =   image.rows;
    img_width   =   image.cols;
    pad_left    =   left;
    pad_top     =   top;

    cv::copyMakeBorder(img, img, top, bottom, left, right, cv::BORDER_CONSTANT, cv::Scalar(114, 114, 114));
    return cv::dnn::blobFromImage(img, 1.0 / 255.0, cv::Size(input_width, input_height),
                                  cv::Scalar(0, 0, 0), true, false, CV_32F);
}
//----------------------------------------------------------------------------------------
std::vector<DetObject> YoloDetect::postprocess() {
    void* out_ptr       =   getOutputData(0);
    std::vector<int> out_shape = getOutputShape(0);
    const float* output =   static_cast<const float*>(out_ptr);
    int num_channels    =   out_shape[1];
    int num_rows        =   out_shape[2];
    float gain          =   std::min(static_cast<float>(input_height) / img_height, 
                                                static_cast<float>(input_width) / img_width);
    std::vector<cv::Rect2d> boxes;
    std::vector<float>      scores;
    std::vector<int>        class_ids;
    
    scores.reserve(num_rows);
    class_ids.reserve(num_rows);
    boxes.reserve(num_rows);

    for (int i = 0; i < num_rows; ++i) {
        float max_score = 0.f;
        int max_class = 0;
        for (int c = 4; c < num_channels; ++c) {
            float v = output[c * num_rows + i];
            if (v > max_score) {
                max_score = v;
                max_class = c - 4;
            }
        }
        if (max_score < conf_thres) continue;

        float cx    = output[0 * num_rows + i] - pad_left;
        float cy    = output[1 * num_rows + i] - pad_top;
        float bw    = output[2 * num_rows + i];
        float bh    = output[3 * num_rows + i];
        float left  = (cx - bw / 2.f) / gain;
        float top   = (cy - bh / 2.f) / gain;
        float width = bw / gain;
        float height = bh / gain;

        class_ids.push_back(max_class);
        scores.push_back(max_score);
        boxes.push_back(cv::Rect2f(left, top, width, height));
    }

    std::vector<int> indices;
    cv::dnn::NMSBoxes(boxes, scores, conf_thres, iou_thres, indices);

    std::vector<DetObject> result;
    result.reserve(indices.size());
    for (int idx : indices) {
        result.push_back({boxes[idx], class_ids[idx], scores[idx]});
    }
    return result;
}
//----------------------------------------------------------------------------------------
std::vector<DetObject> YoloDetect::predict(const cv::Mat& image) {
    cv::Mat blob            = preprocess(image);
    const size_t input_size = blob.total() * blob.elemSize();
    if (!setInputData(0, blob.ptr<float>(), input_size))
        return {};
    if (!infer())
        return {};
    return postprocess();
}
//----------------------------------------------------------------------------------------
cv::Mat YoloDetect::plot(const cv::Mat& image, const std::vector<DetObject>& detections) const {
    cv::Mat out = image.clone();
    cv::Scalar color(0, 255, 0);
    for (const auto& d : detections) {
        cv::rectangle(out, cv::Rect(d.box), color, 2);
        char conf_buf[16];
        snprintf(conf_buf, sizeof(conf_buf), "%.2f", d.conf);
        std::string label = std::string(CLASS_NAMES[d.class_id]) + ": " + conf_buf;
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