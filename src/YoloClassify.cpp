#include "YoloClassify.hpp"
#include <algorithm>
#include <cmath>
#include <cstdio>

YoloClassify::YoloClassify(const std::string& engine_path)
    : TrtInfer(engine_path) {
    m_input_shape = getInputShape(0);
}
//----------------------------------------------------------------------------------------

void YoloClassify::PreProcess(const cv::Mat& image, cv::Mat& out) {

    int input_size  = m_input_shape[2];
    int h       = image.rows;
    int w       = image.cols;
    int new_w, new_h;
    if (w <= h) {
        new_w = input_size;
        new_h = static_cast<int>(static_cast<float>(new_w) * h / w);
    } else {
        new_h = input_size;
        new_w = static_cast<int>(static_cast<float>(new_h) * w / h);
    }
    cv::Mat resized = image.clone();
    cv::resize(image, resized, cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

    int left = static_cast<int>(std::round((new_w - input_size) / 2.0));
    int top  = static_cast<int>(std::round((new_h - input_size) / 2.0));
    cv::Rect crop_roi(left, top, input_size, input_size);
    cv::Mat crop = resized(crop_roi).clone();
    cv::dnn::blobFromImage(crop, out, 1.0 / 255.0, cv::Size(input_size, input_size),
                                  cv::Scalar(0, 0, 0), true, false, CV_32F);
    return;
}
//----------------------------------------------------------------------------------------

ClsResult YoloClassify::PostProcess() {
    void* out_ptr            = getOutputData(0);
    std::vector<int> out_shape = getOutputShape(0);
    const float* output      = static_cast<const float*>(out_ptr);
    int num_classes          = out_shape.empty() ? 0 : out_shape.back();
    int max_class            = 0;
    float max_score         = output[0];
    for (int c = 1; c < num_classes; ++c) {
        if (output[c] > max_score) {
            max_score = output[c];
            max_class = c;
        }
    }
    return {max_class, max_score};
}
//----------------------------------------------------------------------------------------
ClsResult YoloClassify::predict(const cv::Mat& image) {
    cv::Mat blob;
    PreProcess(image, blob);
    const size_t input_size_bytes = blob.total() * blob.elemSize();
    if (!setInputData(0, blob.ptr<float>(), input_size_bytes))
        return {-1, 0.f};
    if (!infer())
        return {-1, 0.f};
    return PostProcess();
}
//----------------------------------------------------------------------------------------

cv::Mat YoloClassify::plot(const cv::Mat& image, const ClsResult& result) const {
    cv::Mat out = image.clone();
    char buf[64];
    snprintf(buf, sizeof(buf), "%d  %.3f", result.id, result.conf);
    std::string label(buf);
    int baseline   = 0;
    double font_scale = 0.8;
    int thickness   = 2;
    cv::Size ts     = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, font_scale, thickness, &baseline);
    const int pad   = 4;
    int x           = 10;
    int y           = 30;
    cv::rectangle(out, cv::Point(x, y - ts.height - baseline), cv::Point(x + ts.width + 2 * pad, y + baseline), cv::Scalar(0, 0, 0), -1);
    cv::putText(out, label, cv::Point(x + pad, y - 2), cv::FONT_HERSHEY_SIMPLEX, font_scale, cv::Scalar(0, 255, 0), thickness);
    return out;
}
//----------------------------------------------------------------------------------------
