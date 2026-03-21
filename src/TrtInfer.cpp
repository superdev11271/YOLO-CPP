#include "TrtInfer.hpp"
#include <chrono>
#include <fstream>
#include <limits>

namespace {
bool checkCuda(cudaError_t err, const std::string& what) {
    if (err != cudaSuccess) {
        std::cerr << what << ": " << cudaGetErrorString(err) << std::endl;
        return false;
    }
    return true;
}
}

//----------------------------------------------------------------------------------------
TrtInfer::TrtInfer(const std::string& engine_path)
{
    try {
        std::ifstream file(engine_path, std::ios::binary);
        if (!file.is_open()) {
            throw std::runtime_error("Cannot open engine file: " + engine_path);
        }
        file.seekg(0, std::ios::end);
        std::streamsize size = file.tellg();
        if (size <= 0) {
            throw std::runtime_error("Engine file is empty: " + engine_path);
        }
        file.seekg(0, std::ios::beg);
        std::vector<char> trtModelStream(static_cast<size_t>(size));
        if (!file.read(trtModelStream.data(), size)) {
            throw std::runtime_error("Failed to read engine file: " + engine_path);
        }

        initLibNvInferPlugins(&this->gLogger, "");
        this->runtime = nvinfer1::createInferRuntime(this->gLogger);
        if (!this->runtime) {
            throw std::runtime_error("Failed to create TensorRT runtime");
        }
        this->engine = this->runtime->deserializeCudaEngine(trtModelStream.data(), static_cast<size_t>(size));
        if (!this->engine) {
            throw std::runtime_error("Failed to deserialize CUDA engine");
        }

        this->context = this->engine->createExecutionContext();
        if (!this->context) {
            throw std::runtime_error("Failed to create TensorRT execution context");
        }

        cudaError_t err = cudaStreamCreate(&this->stream);
        if (err != cudaSuccess) {
            throw std::runtime_error(std::string("cudaStreamCreate failed: ") + cudaGetErrorString(err));
        }

        for (int i = 0; i < this->engine->getNbIOTensors(); ++ i) {
            std::string tensorName = this->engine->getIOTensorName(i);
            nvinfer1::TensorIOMode tensorType = this->engine->getTensorIOMode(tensorName.data());
            nvinfer1::DataType tensorDatatype = this->engine->getTensorDataType(tensorName.data());
            size_t type_byte = this->type_to_size(tensorDatatype);
            if (tensorType == nvinfer1::TensorIOMode::kINPUT) {
                this->input_names.push_back(tensorName);
                this->input_name_to_index[tensorName] = static_cast<int>(this->input_names.size()) - 1;
                this->input_type_bytes.push_back(type_byte);
            } else if(tensorType == nvinfer1::TensorIOMode::kOUTPUT){
                this->output_names.push_back(tensorName);
                this->output_name_to_index[tensorName] = static_cast<int>(this->output_names.size()) - 1;
                this->output_type_bytes.push_back(type_byte);
            }
        }

        for (size_t i = 0; i < this->input_names.size(); ++i){
            nvinfer1::Dims tensorShape = this->engine->getTensorShape(this->input_names[i].data());
            if(this->isDynamic(tensorShape)){
                tensorShape = engine->getProfileShape(this->input_names[i].data(), ENGINE_PROFILE, nvinfer1::OptProfileSelector::kMAX);
            }
            void* d_ptr;
            size_t bytes = this->get_size_by_dims(tensorShape) * this->input_type_bytes[i];
            err = cudaMalloc(&d_ptr, bytes);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
            }
            if (!this->context->setInputShape(this->input_names[i].data(), tensorShape)) {
                throw std::runtime_error("Failed to set input shape for tensor: " + this->input_names[i]);
            }
            if (!this->context->setInputTensorAddress(this->input_names[i].data(), d_ptr)) {
                throw std::runtime_error("Failed to set input tensor address for tensor: " + this->input_names[i]);
            }
            this->input_cuda_ptrs.push_back(d_ptr);
        }
        
        for (size_t i = 0; i < this->output_names.size(); ++i){
            nvinfer1::Dims tensorShape = this->context->getTensorShape(this->output_names[i].data());
            if (this->isDynamic(tensorShape)) {
                throw std::runtime_error(
                    "Output shape is still dynamic after setting max input shapes: " + this->output_names[i]
                );
            }
            void* d_ptr;
            size_t bytes = this->get_size_by_dims(tensorShape) * this->output_type_bytes[i];
            err = cudaMalloc(&d_ptr, bytes);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
            }
            void *h_ptr;
            err = cudaHostAlloc(&h_ptr, bytes, 0);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("cudaHostAlloc failed: ") + cudaGetErrorString(err));
            }
            if (!this->context->setOutputTensorAddress(this->output_names[i].data(), d_ptr)) {
                throw std::runtime_error("Failed to set output tensor address for tensor: " + this->output_names[i]);
            }
            this->output_cuda_ptrs.push_back(d_ptr);
            this->output_host_ptrs.push_back(h_ptr);
        }
    } catch (...) {
        this->releaseResources();
        throw;
    }
}
//----------------------------------------------------------------------------------------

TrtInfer::~TrtInfer()
{
    this->releaseResources();
}
//----------------------------------------------------------------------------------------

int TrtInfer::getNumInputs() const
{
    return this->input_names.size();
}
//----------------------------------------------------------------------------------------

int TrtInfer::getNumOutputs() const
{
    return this->output_names.size();
}
//----------------------------------------------------------------------------------------

std::string TrtInfer::getInputName(int index) const
{
    if (index < 0 || index >= static_cast<int>(this->input_names.size()))
        throw std::out_of_range("Input index out of range");
    return this->input_names[index];
}
//----------------------------------------------------------------------------------------

std::string TrtInfer::getOutputName(int index) const
{
    if (index < 0 || index >= static_cast<int>(this->output_names.size()))
        throw std::out_of_range("Output index out of range");
    return this->output_names[index];
}
//----------------------------------------------------------------------------------------

std::vector<int> TrtInfer::getInputShape(int index) const
{
    if (index < 0 || index >= static_cast<int>(this->input_names.size()))
        throw std::out_of_range("Input index out of range");
    return this->getInputShape(this->input_names[index]);
}
//----------------------------------------------------------------------------------------

std::vector<int> TrtInfer::getInputShape(const std::string& name) const
{
    nvinfer1::Dims dims = this->context->getTensorShape(name.data());
    return this->dimsToVector(dims);
}
//----------------------------------------------------------------------------------------

std::vector<int> TrtInfer::getOutputShape(int index) const
{
    if (index < 0 || index >= static_cast<int>(this->output_names.size()))
        throw std::out_of_range("Output index out of range");
    return this->getOutputShape(this->output_names[index]);
}
//----------------------------------------------------------------------------------------

std::vector<int> TrtInfer::getOutputShape(const std::string& name) const
{
    nvinfer1::Dims dims = this->context->getTensorShape(name.data());
    return this->dimsToVector(dims);
}
//----------------------------------------------------------------------------------------

bool TrtInfer::setInputData(int index, void* data, size_t size)
{
    if (index < 0 || index >= static_cast<int>(this->input_names.size()))
        return false;
    if (data == nullptr)
        return false;
    nvinfer1::Dims dims = this->context->getTensorShape(this->input_names[index].data());
    size_t requiredSize = this->get_size_by_dims(dims) * this->input_type_bytes[index];
    if(size != requiredSize){
        std::cerr << "Input size mismatch!" << std::endl;
        return false;
    }
    cudaError_t err = cudaMemcpyAsync(this->input_cuda_ptrs[index], data, size, cudaMemcpyHostToDevice, this->stream);
    if (err != cudaSuccess)
    {        
        std::cerr << "CUDA memcpy failed: "<< cudaGetErrorString(err) << std::endl;
        return false;
    }
    return true;
}
//----------------------------------------------------------------------------------------

bool TrtInfer::setInputShape(int index, const std::vector<int>& shape)
{
    if (index < 0 || index >= static_cast<int>(this->input_names.size()))
        return false;
    return this->setInputShape(this->input_names[index], shape);
}
//----------------------------------------------------------------------------------------

bool TrtInfer::setInputShape(const std::string& name, const std::vector<int>& shape)
{
    if (this->getInputIndex(name) < 0) {
        std::cerr << "Unknown tensor name: " << name << std::endl;
        return false;
    }
    nvinfer1::Dims dims = this->vectorToDims(shape);
    if (this->isInputDynamic(name)) {
        nvinfer1::Dims minDims = this->engine->getProfileShape(name.data(), ENGINE_PROFILE, nvinfer1::OptProfileSelector::kMIN);
        nvinfer1::Dims maxDims = this->engine->getProfileShape(name.data(), ENGINE_PROFILE, nvinfer1::OptProfileSelector::kMAX);
        if (!this->isDimsInRange(dims, minDims, maxDims)) {
            std::cerr << "Input shape is out of profile range!" << std::endl;
            return false;
        }
    }
    if(!this->context->setInputShape(name.data(), dims)){
        std::cerr << "Invalid input shape!" << std::endl;
        return false;
    }
    return true;
}
//----------------------------------------------------------------------------------------

bool TrtInfer::setInputData(const std::string& name, void* data, size_t size)
{
    int index = this->getInputIndex(name);
    if (index < 0) {
        std::cerr << "Unknown tensor name: " << name << std::endl;
        return false;
    }
    return this->setInputData(index, data, size);
}
//----------------------------------------------------------------------------------------

void* TrtInfer::getOutputData(int index)
{
    if (index < 0 || index >= static_cast<int>(this->output_host_ptrs.size()))
        return nullptr;
    return this->output_host_ptrs[index];
}
//----------------------------------------------------------------------------------------

void* TrtInfer::getOutputData(const std::string& name)
{
    int index = this->getOutputIndex(name);
    if (index < 0)
        return nullptr;
    if (index >= static_cast<int>(this->output_host_ptrs.size()))
        return nullptr;
    return this->output_host_ptrs[index];
}
//----------------------------------------------------------------------------------------

bool TrtInfer::isInputDynamic(int index) const
{
    if (index < 0 || index >= static_cast<int>(this->input_names.size()))
        return false;
    nvinfer1::Dims dims = this->engine->getTensorShape(this->input_names[index].data());
    return this->isDynamic(dims);
}
//----------------------------------------------------------------------------------------

bool TrtInfer::isInputDynamic(const std::string& name) const
{
    if (this->getInputIndex(name) < 0) {
        return false;
    }
    nvinfer1::Dims dims = this->engine->getTensorShape(name.data());
    return this->isDynamic(dims);
}
//----------------------------------------------------------------------------------------

bool TrtInfer::infer()
{
    if (!this->context->enqueueV3(this->stream)) {
        std::cerr << "enqueueV3 failed" << std::endl;
        return false;
    }
    for (size_t i = 0; i < this->output_names.size(); ++i) {
        nvinfer1::Dims dims = this->context->getTensorShape(this->output_names[i].data());
        size_t osize = this->get_size_by_dims(dims) * this->output_type_bytes[i];
        cudaError_t err = cudaMemcpyAsync(this->output_host_ptrs[i], this->output_cuda_ptrs[i], osize, cudaMemcpyDeviceToHost, this->stream);
        if (err != cudaSuccess)
        {
            std::cerr << "CUDA memcpy failed: "<< cudaGetErrorString(err) << std::endl;
            return false;
        }
    }
    cudaError_t sync_err = cudaStreamSynchronize(this->stream);
    if (sync_err != cudaSuccess) {
        std::cerr << "cudaStreamSynchronize failed: " << cudaGetErrorString(sync_err) << std::endl;
        return false;
    }
    return true;
}
//----------------------------------------------------------------------------------------

bool TrtInfer::warmup()
{
    std::vector<std::vector<unsigned char>> inputBuffers(this->input_names.size());
    for (size_t i = 0; i < this->input_names.size(); ++i) {
        nvinfer1::Dims dims = this->context->getTensorShape(this->input_names[i].data());
        size_t size = this->get_size_by_dims(dims) * this->input_type_bytes[i];
        inputBuffers[i].assign(size, 0);
    }

    for (int cnt = 0; cnt < WARMUP_CNT; cnt++) {
        for (size_t i = 0; i < this->input_names.size(); ++i) {
            void* h_ptr = inputBuffers[i].data();
            size_t size = inputBuffers[i].size();
            if(!this->setInputData(static_cast<int>(i), h_ptr, size)){
                return false;
            }
        }
        if(!this->infer()){
            return false;
        }
    }
    return true;
}
//----------------------------------------------------------------------------------------

void TrtInfer::showModelSummary(){
    for (size_t i = 0; i < this->input_names.size(); ++i){
        std::cout << "Input " << i << ": " << this->input_names[i] << " -> ";
        nvinfer1::Dims tensorShape = this->engine->getTensorShape(this->input_names[i].data());
        if(this->isDynamic(tensorShape)){
            std::cout << "[Dynamic] ";
            std::cout << "Min: ";
            this->printDims(engine->getProfileShape(this->input_names[i].data(), ENGINE_PROFILE, nvinfer1::OptProfileSelector::kMIN));
            std::cout << "Opt: ";
            this->printDims(engine->getProfileShape(this->input_names[i].data(), ENGINE_PROFILE, nvinfer1::OptProfileSelector::kOPT));
            std::cout << "Max: ";
            this->printDims(engine->getProfileShape(this->input_names[i].data(), ENGINE_PROFILE, nvinfer1::OptProfileSelector::kMAX));
        }else{
            this->printDims(tensorShape);
        }
        std::cout << std::endl;
    }

    for(size_t i = 0; i < this->output_names.size(); ++i){
        std::cout << "Output " << i << ": " << this->output_names[i] << " -> ";
        this->printDims(this->engine->getTensorShape(this->output_names[i].data()));
        std::cout << std::endl;
    }
}
//----------------------------------------------------------------------------------------

void TrtInfer::showInferTime(int cnt){
    if (cnt <= 0) {
        std::cout << "No timing iterations requested." << std::endl;
        return;
    }

    std::chrono::steady_clock::time_point Tbegin, Tend;
    float total_time = 0.0f;
    float max_time = 0.0f;
    float min_time = 100.0f;
    std::vector<std::vector<unsigned char>> inputBuffers(this->input_names.size());
    for (size_t i = 0; i < this->input_names.size(); ++i) {
        nvinfer1::Dims dims = this->context->getTensorShape(this->input_names[i].data());
        size_t size = this->get_size_by_dims(dims) * this->input_type_bytes[i];
        inputBuffers[i].assign(size, 0);
    }

    for (int i = 0; i < cnt; i++) {
        Tbegin = std::chrono::steady_clock::now();
        for (size_t j = 0; j < this->input_names.size(); ++j) {
            if (!this->setInputData(static_cast<int>(j), inputBuffers[j].data(), inputBuffers[j].size())) {
                std::cerr << "Failed to set input data during timing loop" << std::endl;
                return;
            }
        }
        if (!this->infer()) {
            std::cerr << "Inference failed during timing loop" << std::endl;
            return;
        }
        Tend = std::chrono::steady_clock::now();
        float f = static_cast<float>(std::chrono::duration_cast<std::chrono::milliseconds>(Tend - Tbegin).count());
        if(f > max_time){
            max_time = f;
        }
        if(f < min_time){
            min_time = f;
        }
        total_time += f;
    }
    std::cout << "Min inference time: " << min_time << " ms" << std::endl;
    std::cout << "Max inference time: " << max_time << " ms" << std::endl;
    std::cout << "Average inference time: " << total_time / cnt << " ms" << std::endl;
}
//----------------------------------------------------------------------------------------

std::vector<int> TrtInfer::dimsToVector(const nvinfer1::Dims& dims) const
{
    std::vector<int> output(dims.nbDims);
    for (int i = 0; i < dims.nbDims; i++) {
        output[i] = static_cast<int>(dims.d[i]);
    }
    return output;
}
//----------------------------------------------------------------------------------------

nvinfer1::Dims TrtInfer::vectorToDims(const std::vector<int>& vector) const
{
    nvinfer1::Dims dims;
    dims.nbDims = static_cast<int32_t>(vector.size());
    for (int i = 0; i < dims.nbDims; i++) {
        dims.d[i] = vector[i];
    }
    return dims;
}
//----------------------------------------------------------------------------------------

size_t TrtInfer::get_size_by_dims(const nvinfer1::Dims& dims) const
{
    size_t size = 1;
    for (int i = 0; i < dims.nbDims; i++) {
        if (dims.d[i] <= 0) {
            throw std::runtime_error("Invalid tensor dimension (<= 0)");
        }
        const size_t dim = static_cast<size_t>(dims.d[i]);
        if (size > std::numeric_limits<size_t>::max() / dim) {
            throw std::overflow_error("Tensor size overflow");
        }
        size *= dim;
    }
    return size;
}
//----------------------------------------------------------------------------------------

bool TrtInfer::isDynamic(const nvinfer1::Dims dims) const
{
    for (int i = 0; i < dims.nbDims; ++i)
        if (dims.d[i] == -1)
            return true;
    return false;
}
//----------------------------------------------------------------------------------------

bool TrtInfer::isDimsInRange(const nvinfer1::Dims& dims, const nvinfer1::Dims& minDims, const nvinfer1::Dims& maxDims) const
{
    if (dims.nbDims != minDims.nbDims || dims.nbDims != maxDims.nbDims)
    {
        return false;
    }
    for (int i = 0; i < dims.nbDims; ++i)
    {
        if (dims.d[i] < minDims.d[i] || dims.d[i] > maxDims.d[i])
        {
            return false;
        }
    }
    return true;
}
//----------------------------------------------------------------------------------------

void TrtInfer::printDims(const nvinfer1::Dims& d) const
{
    for (int i = 0; i < d.nbDims; ++i)
        std::cout << d.d[i] << " ";
}
//----------------------------------------------------------------------------------------

size_t TrtInfer::type_to_size(const nvinfer1::DataType& type) const
{
    switch (type) {
        case nvinfer1::DataType::kFLOAT:  return 4;
        case nvinfer1::DataType::kHALF:   return 2;
        case nvinfer1::DataType::kINT8:   return 1;
        case nvinfer1::DataType::kINT32:  return 4;
        case nvinfer1::DataType::kBOOL:   return 1;
        case nvinfer1::DataType::kUINT8:  return 1;
        case nvinfer1::DataType::kFP8:    return 1;
        default: throw std::runtime_error("Unknown DataType");
    }
}
//----------------------------------------------------------------------------------------

void TrtInfer::releaseResources() noexcept
{
    if (this->stream != nullptr) {
        cudaStreamSynchronize(this->stream);
    }
    for (void* ptr : this->input_cuda_ptrs) {
        checkCuda(cudaFree(ptr), "cudaFree input buffer failed");
    }
    for (void* ptr : this->output_cuda_ptrs) {
        checkCuda(cudaFree(ptr), "cudaFree output buffer failed");
    }
    for (void* ptr : this->output_host_ptrs) {
        checkCuda(cudaFreeHost(ptr), "cudaFreeHost output buffer failed");
    }

    this->input_cuda_ptrs.clear();
    this->output_cuda_ptrs.clear();
    this->output_host_ptrs.clear();

    delete this->context;
    this->context = nullptr;
    delete this->engine;
    this->engine = nullptr;
    delete this->runtime;
    this->runtime = nullptr;

    if (this->stream != nullptr) {
        checkCuda(cudaStreamDestroy(this->stream), "cudaStreamDestroy failed");
        this->stream = nullptr;
    }
}
//----------------------------------------------------------------------------------------

int TrtInfer::getInputIndex(const std::string& name) const
{
    auto it = this->input_name_to_index.find(name);
    return (it == this->input_name_to_index.end()) ? -1 : it->second;
}
//----------------------------------------------------------------------------------------

int TrtInfer::getOutputIndex(const std::string& name) const
{
    auto it = this->output_name_to_index.find(name);
    return (it == this->output_name_to_index.end()) ? -1 : it->second;
}
//----------------------------------------------------------------------------------------
