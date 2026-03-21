#pragma once
#include <cuda_runtime_api.h>
#include <NvInferPlugin.h>
#include <NvInfer.h>
#include <unordered_map>
#include <iostream>
#include <string>
#include <vector>

#define ENGINE_PROFILE 0
#define WARMUP_CNT 10

//----------------------------------------------------------------------------------------
class Logger : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) { //kINTERNAL_ERROR ,kERROR ,kWARNING ,kINFO ,kVERBOSE 
            std::cout << "[TensorRT] " << msg << std::endl;
        }
    }
};
//----------------------------------------------------------------------------------------

class TrtInfer
{
private:
    nvinfer1::ICudaEngine*      engine  = nullptr;
    nvinfer1::IRuntime*         runtime = nullptr;
    nvinfer1::IExecutionContext*context = nullptr;
    cudaStream_t                stream  = nullptr;
    Logger                      gLogger;

    std::vector<std::string>    input_names;
    std::vector<std::string>    output_names;
    std::vector<void*>          input_cuda_ptrs;
    std::vector<void*>          output_cuda_ptrs;
    std::vector<void*>          output_host_ptrs;
    std::vector<size_t>         input_type_bytes;
    std::vector<size_t>         output_type_bytes;
    std::unordered_map<std::string, int> input_name_to_index;
    std::unordered_map<std::string, int> output_name_to_index;

    void                        releaseResources() noexcept;
    int                         getInputIndex(const std::string& name) const;
    int                         getOutputIndex(const std::string& name) const;

    std::vector<int>            dimsToVector(const nvinfer1::Dims& dims) const;
    nvinfer1::Dims              vectorToDims(const std::vector<int>& vector) const;
    size_t                      get_size_by_dims(const nvinfer1::Dims& dims) const;
    bool                        isDynamic(const nvinfer1::Dims dims) const;
    bool                        isDimsInRange(const nvinfer1::Dims& dims, const nvinfer1::Dims& minDims, const nvinfer1::Dims& maxDims) const;
    void                        printDims(const nvinfer1::Dims& d) const;
    size_t                      type_to_size(const nvinfer1::DataType& type) const;

public:
    TrtInfer(const std::string& engine_path);
    virtual ~TrtInfer();
    TrtInfer(const TrtInfer&) = delete;
    TrtInfer& operator=(const TrtInfer&) = delete;
    int                         getNumInputs() const;
    int                         getNumOutputs() const;
    std::string                 getInputName(int index) const;
    std::string                 getOutputName(int index) const;
    std::vector<int>            getInputShape(int index) const;
    std::vector<int>            getInputShape(const std::string& name) const;
    std::vector<int>            getOutputShape(int index) const;
    std::vector<int>            getOutputShape(const std::string& name) const;
    bool                        setInputShape(int index, const std::vector<int>& shape);
    bool                        setInputShape(const std::string& name, const std::vector<int>& shape);
    bool                        setInputData(int index, void* data, size_t size);
    bool                        setInputData(const std::string& name, void* data, size_t size);
    void*                       getOutputData(int index);
    void*                       getOutputData(const std::string& name);
    bool                        isInputDynamic(int index) const;
    bool                        isInputDynamic(const std::string& name) const;
    bool                        infer();
    bool                        warmup();
    void                        showModelSummary();
    void                        showInferTime(int cnt = 50);
};
//----------------------------------------------------------------------------------------