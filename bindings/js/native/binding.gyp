{
  "targets": [
    {
      "target_name": "fte_native",
      "sources": [
        "addon.c",
        "../csrc/src/api.c",
        "../csrc/src/cpu.c",
        "../csrc/src/loader.c",
        "../csrc/src/model_bert.c",
        "../csrc/src/pack.c",
        "../csrc/src/tensor.c",
        "../csrc/src/threadpool.c",
        "../csrc/src/layer_matmul_names.c",
        "../csrc/src/kernels/kernels.c",
        "../csrc/src/tokenizer/tokenizer.c"
      ],
      "include_dirs": ["../csrc/include", "../csrc/src"],
      "libraries": ["-lm"],
      "cflags_c": ["-O3", "-std=gnu11", "-ffp-contract=off"],
      "xcode_settings": { "OTHER_CFLAGS": ["-O3", "-std=gnu11", "-ffp-contract=off"] }
    }
  ]
}
