/****************************************************\
 *
 * Copyright (C) 2019 All Rights Reserved
 * Last modified: 2025.05.11 10:54:49
 *
\****************************************************/

#ifndef _FLAGS_H__
#define _FLAGS_H__

#include <gflags/gflags.h>

DECLARE_bool(debug);
DECLARE_bool(daemonize);
DECLARE_bool(standalone);
DECLARE_int32(http_port);
DECLARE_int32(http_monitor_port);
DECLARE_int32(timeout_connect);
DECLARE_int32(timeout_read);
DECLARE_bool(ipv6);
DECLARE_string(model_path);
DECLARE_string(device);
DECLARE_string(tp_devices);
DECLARE_int32(load_threads);
DECLARE_int32(max_seq_len);
DECLARE_int32(max_batch_size);
DECLARE_bool(decode_graph);
DECLARE_string(profile_dir);

#endif

/* vim: set expandtab nu ts=2 sw=2 sts=2: */
