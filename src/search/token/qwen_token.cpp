/****************************************************\
 *
 * Copyright (C) 2019 All Rights Reserved
 * Last modified: 2026.12.14 19:31:00
 *
\****************************************************/

#include "qwen_token.h"
#include <algorithm>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <glog/logging.h>
#include <string_utils.h>
#include <unicode/uchar.h>
#include <unicode/utf8.h>

QwenToken::QwenToken(const std::string& dir, int max_slots) {
  std::string tokenizer_file = dir + "/tokenizer.json";
  std::string pattern;
  CoreBPE::StringMap<size_t> special_tokens;
  CoreBPE::HashMap<size_t, std::vector<uint8_t>> decode_only;
  auto ranks = CoreBPE::data_gym_to_mergeable_bpe_ranks(tokenizer_file, pattern, special_tokens, decode_only);
  int n_vocab = ranks.size() + decode_only.size() + special_tokens.size();
  for (const auto* name : {"<|endoftext|>", "<|im_end|>"}) {
    auto it = special_tokens.find(name);
    if (it != special_tokens.end()) {
      _eos_token_ids.push_back(it->second);
    }
  }

  std::ifstream generation_file(dir + "/generation_config.json");
  if (generation_file.is_open()) {
    const auto generation = nlohmann::json::parse(generation_file);
    const auto eos = generation.find("eos_token_id");
    if (eos != generation.end() && !eos->is_null()) {
      if (eos->is_number_integer()) {
        _eos_token_ids = {eos->get<int64_t>()};
      }
      else if (eos->is_array()) {
        _eos_token_ids = eos->get<std::vector<int64_t>>();
      }
      else {
        throw std::invalid_argument("eos_token_id must be an integer or array");
      }
    }
  }
  // Standalone tokenizer callers may only have tokenizer.json.
  std::ifstream config_file(dir + "/config.json");
  if (config_file.is_open()) {
    const auto config = nlohmann::json::parse(config_file);
    const auto& text = config.contains("text_config") ? config.at("text_config") : config;
    _trim_prompt = config.value("model_type", std::string()) == "qwen3_5";
    const auto vocab_size = text.at("vocab_size").get<int64_t>();
    for (int64_t id : _eos_token_ids) {
      if (id < 0 || id >= vocab_size) {
        throw std::invalid_argument("EOS token is outside the vocabulary");
      }
    }
  }

  LOG(INFO) << "Special Len[" << special_tokens.size() << "] Vocab Count[" << n_vocab << "]";
  _encoding = new TikTokenEncoding(
    "Qwen",
    pattern,
    ranks,
    special_tokens,
    n_vocab,
    max_slots,
    decode_only
    );
}

QwenToken::~QwenToken() {
  delete _encoding;
}

std::string QwenToken::format_prompt(const std::string& prompt) const {
  // Single-turn chat, enable_thinking=false. Qwen3.8 trims user content.
  size_t first = 0, last = prompt.size();
  if (_trim_prompt) {
    first = prompt.size();
    for (size_t i = 0; i < prompt.size();) {
      const size_t pos = i;
      UChar32 c;
      U8_NEXT(prompt.data(), i, prompt.size(), c);
      if (u_isUWhiteSpace(c) || (c >= 0x1c && c <= 0x1f)) continue;
      if (first == prompt.size()) first = pos;
      last = i;
    }
  }
  return "<|im_start|>user\n" + prompt.substr(first, last - first) +
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

bool QwenToken::is_eos(int64_t token_id) const {
  return std::find(_eos_token_ids.begin(), _eos_token_ids.end(), token_id) != _eos_token_ids.end();
}

std::vector<size_t> QwenToken::encode(
  const std::string& text
  ) {
  return _encoding->encode(
    mycommon::utf8_normalize(text),
    std::unordered_set<std::string>({"all"}),
    std::unordered_set<std::string>({"all"})
    );
}
  
std::string QwenToken::decode(
  const std::vector<size_t>& ids
  ) {
  return _encoding->decode(
	  ids
    );
}

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
