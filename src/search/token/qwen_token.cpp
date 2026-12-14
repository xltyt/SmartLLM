/****************************************************\
 *
 * Copyright (C) 2019 All Rights Reserved
 * Last modified: 2026.09.23 11:25:54
 *
\****************************************************/

#include "qwen_token.h"
#include <algorithm>
#include <fstream>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <iomanip>
#include <sstream>
#include <glog/logging.h>
#include <file_utils.h>
#include <common.h>

QwenToken::QwenToken(const std::string& dir, int max_slots) {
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
    const auto vocab_size = nlohmann::json::parse(config_file).at("vocab_size").get<int64_t>();
    for (int64_t id : _eos_token_ids) {
      if (id < 0 || id >= vocab_size) {
        throw std::invalid_argument("EOS token is outside the vocabulary");
      }
    }
  }

  std::string tokenizer_file = dir + "/tokenizer.json";
  auto ranks = CoreBPE::data_gym_to_mergeable_bpe_ranks(tokenizer_file);
  int n_vocab = ranks.size();

  std::vector<std::string> specials;
  CoreBPE::StringMap<size_t> special_tokens;
  {
		std::string json_content = mycommon::file_read(tokenizer_file);
    rapidjson::Document doc; 
    rapidjson::ParseResult ok = doc.Parse(json_content.c_str());
    if (ok && doc.IsObject()) {
      if (doc.HasMember("added_tokens") && doc["added_tokens"].IsArray()) {
        for (int j = 0; j < doc["added_tokens"].Size(); j++) {
          rapidjson::Value& json_add_token = doc["added_tokens"][j];
          if (json_add_token.IsObject()) {
            int token_id = GET_JSON_INT(json_add_token, "id", -1);
            std::string token_content = GET_JSON_STRING(json_add_token, "content", "");
            bool token_special = GET_JSON_BOOL(json_add_token, "special", false);
            if (-1 == token_id) {
              LOG(WARNING) << "data_gym_to_mergeable_bpe_ranks Load AddToken[" << j << "] Id Empty";
              continue;
            }
            //if (!token_special) {
            //  continue;
            //}
            special_tokens[token_content] = token_id;
            n_vocab++;
          }
        }
      }
    }
  }
  LOG(INFO) << "Special Len[" << special_tokens.size() << "] Vocab Count[" << n_vocab << "]";
  _encoding = new TikTokenEncoding(
    "Qwen",
    "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}| ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
    ranks,
    special_tokens,
    n_vocab,
    max_slots
    );
}

QwenToken::~QwenToken() {
  delete _encoding;
}

std::string QwenToken::format_prompt(const std::string& prompt) const {
  // Qwen3 single-turn chat, enable_thinking=false.
  return "<|im_start|>user\n" + prompt +
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
}

bool QwenToken::is_eos(int64_t token_id) const {
  return std::find(_eos_token_ids.begin(), _eos_token_ids.end(), token_id) != _eos_token_ids.end();
}

std::vector<size_t> QwenToken::encode(
  const std::string& text
  ) {
  return _encoding->encode(
	  text,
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
