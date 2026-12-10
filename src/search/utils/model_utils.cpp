/****************************************************\
 *
 * Copyright (C) 2019 All Rights Reserved
 * Last modified: 2026.12.10 11:27:29
 *
\****************************************************/

#include "model_utils.h"
#include <safetensors.hh>
#include <fstream>
#include <nlohmann/json.hpp>
#include <file_utils.h>
#include <string_utils.h>
#include <c10/core/DeviceGuard.h>
#include <set>
#include <algorithm>
#include <deque>
#include <future>
#include <memory>

using SafetensorsData = std::unique_ptr<safetensors::safetensors_t>;

static torch::ScalarType convert_dtype(safetensors::dtype dtype) {
  switch (dtype) {
    case safetensors::kFLOAT16:  return torch::kFloat16;
    case safetensors::kBFLOAT16: return torch::kBFloat16;
    case safetensors::kFLOAT32:  return torch::kFloat32;
    case safetensors::kFLOAT64:  return torch::kFloat64;
    case safetensors::kINT8:     return torch::kInt8;
    case safetensors::kINT16:    return torch::kInt16;
    case safetensors::kINT32:    return torch::kInt32;
    case safetensors::kINT64:    return torch::kInt64;
    case safetensors::kUINT8:    return torch::kUInt8;
    default:
    throw std::runtime_error("Unsupported dtype");
  }
}

void load_module_from_safetensors(torch::nn::Module& module, const std::string& file_path, bool strict /*= true*/) {
  load_module_from_safetensors({{module}}, file_path, strict);
}

void load_module_from_safetensors_dir(torch::nn::Module& module, const std::string& dir_path, bool strict /*= true*/, int load_threads /*= 1*/) {
  load_module_from_safetensors_dir({{module}}, dir_path, strict, load_threads);
}

static SafetensorsData read_safetensors(const std::string& file_path) {
  LOG(INFO) << "Loading[" << file_path << "]...";
  // Parse
  std::string warn;
  std::string err;
  auto data = std::make_unique<safetensors::safetensors_t>();
  auto& st = *data;
  if (!safetensors::load_from_file(file_path, &st, &warn, &err)) {
    throw std::runtime_error("Failed to parse safetensors[" + err + "]");
  }
  if (!safetensors::validate_data_offsets(st, err)) {
    throw std::runtime_error("Invalid data_offsets[" + err + "]");
  }
  return data;
}

static void load_module_from_weights(
  const std::vector<WeightTarget>& targets,
  const safetensors::safetensors_t& st,
  bool strict
  ) {
  // Build Name => Tensor
  const uint8_t* data = st.mmaped ? st.databuffer_addr : st.storage.data();
  std::unordered_map<std::string, torch::Tensor> weight_map;
  const std::vector<std::string> tensor_keys = st.tensors.keys();
  for (int i = 0; i < st.tensors.size(); i++) {
    safetensors::tensor_t tensor_info;
    if (!st.tensors.at(i, &tensor_info)) {
      throw std::runtime_error("Failed to get safetensors[" + std::to_string(i) + "]");
    }
    const std::string& name = tensor_keys[i];
    
    // Shape
    std::vector<int64_t> shape(tensor_info.shape.begin(), tensor_info.shape.end());

    // Type
    auto dtype = convert_dtype(tensor_info.dtype);
    
    // Ptr
    const void* data_ptr = data + tensor_info.data_offsets[0];
    
    // Tensor
    auto tensor = torch::from_blob(
        const_cast<void*>(data_ptr),
        shape,
        torch::TensorOptions().dtype(dtype));
    
    weight_map[name] = tensor;
  }
  
  // Load
  torch::NoGradGuard no_grad;
  for (const auto& target : targets) {
    auto load_tensor = [&](const std::string& name, torch::Tensor dst) {
      auto it = weight_map.find(name);
      if (it == weight_map.end()) {
        if (strict) {
          throw std::runtime_error(name + " not found in safetensors");
        }
        else {
          return;
        }
      }
      auto weight = it->second;
      if (target.weight_filter && !target.weight_filter(name, weight)) {
        return;
      }
      if (!weight.defined() || weight.sizes() != dst.sizes()) {
        throw std::runtime_error("shape mismatch: " + name);
      }
      c10::DeviceGuard guard(dst.device());
      dst.copy_(weight.to(dst.dtype()), /*non_blocking=*/false);
    };

    for (auto& p : target.module.named_parameters()) {
      //LOG(INFO) << "Load Key[" << p.key() << "]";
      load_tensor(p.key(), p.value());
    }
    for (auto& b : target.module.named_buffers()) {
      if (weight_map.count(b.key())) {
        load_tensor(b.key(), b.value());
      }
    }
  }
}

void load_module_from_safetensors(
  const std::vector<WeightTarget>& targets,
  const std::string& file_path,
  bool strict /*= true*/
  ) {
  auto data = read_safetensors(file_path);
  load_module_from_weights(targets, *data, strict);
}

void load_module_from_safetensors_dir(
  const std::vector<WeightTarget>& targets,
  const std::string& dir_path,
  bool strict /*= true*/,
  int load_threads /*= 1*/
  ) {
  TORCH_CHECK(load_threads > 0, "load_threads must be positive");
  LOG(INFO) << "Loading[" << dir_path << "]...";
  const std::string& index_path = dir_path + "/model.safetensors.index.json";
  if (!mycommon::file_exist(index_path)) {
    load_module_from_safetensors(targets, dir_path + "/model.safetensors", strict);
    return;
  }
  auto config = nlohmann::json::parse(std::ifstream(index_path));
  std::set<std::string> files;
  for (auto& [name, file] : config["weight_map"].items()) {
    files.insert(file.get<std::string>());
  }
  const size_t concurrency = std::min(files.size(), static_cast<size_t>(load_threads));
  LOG(INFO) << "Loading shards: count=" << files.size() << ", threads=" << concurrency;
  if (load_threads == 1 || files.size() < 2) {
    for (const auto& file : files) {
      load_module_from_safetensors(targets, dir_path + "/" + file, false);
    }
    return;
  }

  // Only reads run in background threads. Keep all module/NPU writes on the
  // calling thread, in the original file order.
  const std::vector<std::string> paths(files.begin(), files.end());
  // These futures also join outstanding readers when loading throws.
  std::deque<std::future<SafetensorsData>> pending;
  size_t next_file = 0;
  for (size_t i = 0; i < concurrency; ++i) {
    pending.push_back(std::async(std::launch::async, read_safetensors, dir_path + "/" + paths[next_file++]));
  }
  for (size_t i = 0; i < paths.size(); ++i) {
    auto data = pending.front().get();
    pending.pop_front();
    load_module_from_weights(targets, *data, false);
    // Release this shard before refilling the window: at most load_threads
    // shards can be read or retained, including the shard being copied.
    data.reset();
    if (next_file < paths.size()) {
      pending.push_back(std::async(std::launch::async, read_safetensors, dir_path + "/" + paths[next_file++]));
    }
  }
}

static std::string format_scalar(double value, const TensorPrintOptions & options, int width) {
  std::ostringstream stream;
  if (!std::isfinite(value)) {
    if (std::isnan(value)) {
      stream << "nan";
    } else {
      stream << (value > 0 ? "inf" : "-inf");
    }
  }
  else if (options.sci_mode) {
    stream << std::scientific << std::setprecision(options.precision) << value;
  }
  else {
    stream << std::fixed << std::setprecision(options.precision) << value;
  }
  const auto formatted = stream.str();
  if (static_cast<int>(formatted.size()) >= width) {
    return formatted;
  }
  return std::string(static_cast<std::size_t>(width - static_cast<int>(formatted.size())), ' ') + formatted;
}

static int scalar_width(double value, const TensorPrintOptions & options) {
  return static_cast<int>(format_scalar(value, options, 0).size());
}

static std::string format_tensor_recursive(
  const torch::Tensor & tensor,
  int indent,
  bool summarize,
  int width,
  const TensorPrintOptions & options
  ) {
  if (tensor.dim() == 0) {
    return format_scalar(tensor.item<double>(), options, width);
  }

  const auto size = tensor.size(0);
  const bool omit_middle = summarize && size > 2 * options.edgeitems;
  std::vector<std::string> parts;
  auto append_index = [&](std::int64_t index) {
    parts.push_back(
        format_tensor_recursive(tensor[index], indent + 1, summarize, width, options));
  };

  if (tensor.dim() == 1) {
    if (omit_middle) {
      for (int index = 0; index < options.edgeitems; ++index) {
        parts.push_back(format_scalar(tensor[index].item<double>(), options, width));
      }
      parts.emplace_back(" ...");
      for (int index = 0; index < options.edgeitems; ++index) {
        parts.push_back(
            format_scalar(tensor[size - options.edgeitems + index].item<double>(), options, width));
      }
    } else {
      for (std::int64_t index = 0; index < size; ++index) {
        parts.push_back(format_scalar(tensor[index].item<double>(), options, width));
      }
    }

    const int element_length = width + 2;
    const int elements_per_line = std::max(1, (options.linewidth - indent) / element_length);
    std::ostringstream stream;
    stream << '[';
    for (std::size_t index = 0; index < parts.size(); ++index) {
      if (index > 0) {
        if (index % static_cast<std::size_t>(elements_per_line) == 0) {
          stream << ",\n" << std::string(static_cast<std::size_t>(indent + 1), ' ');
        } else {
          stream << ", ";
        }
      }
      stream << parts[index];
    }
    stream << ']';
    return stream.str();
  }

  if (omit_middle) {
    for (int index = 0; index < options.edgeitems; ++index) {
      append_index(index);
    }
    parts.emplace_back("...");
    for (int index = 0; index < options.edgeitems; ++index) {
      append_index(size - options.edgeitems + index);
    }
  } else {
    for (std::int64_t index = 0; index < size; ++index) {
      append_index(index);
    }
  }

  const std::string separator = "," + std::string(static_cast<std::size_t>(tensor.dim() - 1), '\n') +
    std::string(static_cast<std::size_t>(indent + 1), ' ');
  std::ostringstream stream;
  stream << '[';
  for (std::size_t index = 0; index < parts.size(); ++index) {
    if (index > 0) {
      stream << separator;
    }
    stream << parts[index];
  }
  stream << ']';
  return stream.str();
}

std::string format_tensor(
  const torch::Tensor & tensor,
  const TensorPrintOptions & options /*= {}*/
  ) {
  const auto cpu = tensor.detach().to(torch::kCPU).contiguous();
  if (cpu.numel() == 0) {
    return "tensor([])";
  }

  const auto values = cpu.to(torch::kFloat64).view({-1});
  int width = 1;
  for (std::int64_t index = 0; index < values.numel(); ++index) {
    width = std::max(width, scalar_width(values[index].item<double>(), options));
  }

  const bool summarize = cpu.numel() > options.threshold;
  std::ostringstream stream;
  stream << "tensor(" << format_tensor_recursive(cpu, 7, summarize, width, options) << ')';
  return stream.str();
}

bool check_close(
  const std::string & name,
  const torch::Tensor & actual,
  const torch::Tensor & expected,
  double rtol,
  double atol
  ) {
  if (actual.sizes() != expected.sizes()) {
    LOG(ERROR) << name << ": shape mismatch actual=" << actual.sizes() << ", expected=" << expected.sizes();
    return false;
  }

  const auto actual_flat = actual.flatten().to(torch::kFloat64);
  const auto expected_flat = expected.flatten().to(torch::kFloat64);
  const auto difference = (actual_flat - expected_flat).abs();
  const double max_abs = difference.max().item<double>();
  const double mean_abs = difference.mean().item<double>();
  const double norm_product = actual_flat.norm().item<double>() * expected_flat.norm().item<double>();
  const double cosine = norm_product == 0.0
    ? (torch::equal(actual_flat, expected_flat) ? 1.0 : 0.0)
    : actual_flat.dot(expected_flat).item<double>() / norm_product;
  const bool close = torch::allclose(actual, expected, rtol, atol);

  LOG(INFO) << name << ": max_abs=" << max_abs << ", mean_abs=" << mean_abs << ", cosine=" << cosine << ", allclose=" << std::boolalpha << close;
  return close;
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
