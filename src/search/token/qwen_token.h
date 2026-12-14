/****************************************************\
 *
 * Copyright (C) 2019 All Rights Reserved
 * Last modified: 2026.08.15 16:34:25
 *
\****************************************************/

#ifndef _QWEN_TOKEN_H__
#define _QWEN_TOKEN_H__

#include "tiktoken.h"

class QwenToken {
public:
  QwenToken(const std::string& dir, int max_slots = 128);
  virtual ~QwenToken();

public:
  std::string format_prompt(const std::string& prompt) const;
  bool is_eos(int64_t token_id) const;
  std::vector<size_t> encode(
    const std::string& text
    );
  std::string decode(
    const std::vector<size_t>& ids
    );

protected:
  TikTokenEncoding *_encoding = NULL;

private:
  std::vector<int64_t> _eos_token_ids;
  bool _trim_prompt = false;
};

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
