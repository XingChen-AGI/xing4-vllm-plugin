# vLLM Xing4 插件

[English](README.md) | [简体中文](README_ZH.md)

> 本文档面向 Linux 系统及 Bash 兼容终端。

本软件包以 out-of-tree general plugin 的形式为 vLLM 提供 XingChen Xing4 系列模型支持，无需修改 vLLM 源码即可加载并服务 Xing4 系列权重。每个模型版本通过各自的 `vllm.general_plugins` entry point 注册：

| Entry point | 对应权重 | 模型实现 | Parser 名称 |
|---|---|---|---|
| `xing4_0` | `Xing4_0ForCausalLM`（`model_type: "xing4_0"`） | 插件内 vendored 的 `Xing4_0ForCausalLM` | `xing4_0` |
| `xing4_1_preview` | `Xing4.1-Preview`（`model_type: "Xing4.1-Preview"`） | 复用 vLLM 内置的 MLA + DSA 模型实现 | `xing4_1_preview`、`xing4_0` |
| `xing4_1_flash` | Xing4.1-Flash（`model_type: "xing4_1_flash"`、`Xing4_1FlashForCausalLM`） | 复用 vLLM 内置的 MLA + DSA 模型实现（配置归一化为内置架构，包含共享 indexer 支持） | `xing4_1_flash`、`xing4_0` |

所有版本共享 `vllm_xing4_plugin.parsers` 中的 Xing 系列 reasoning parser（think 块提取）和 tool-call parser（JSON、name+JSON 及 tag 格式）。

Xing4_0 模型实现 vendored 自一个基于上游 commit `2e09247c2d7b6b97d13af6e71a85bf8d1271deb6` 的 vLLM fork，并复用 vLLM 现有运行时层（包括 `vllm.model_executor.layers.mhc`）。插件不包含自定义 CUDA kernel，也不需要额外编译。

## Xing4_0 模型特性

Xing4_0 采用 MLA（Multi-head Latent Attention）、MoE（Mixture-of-Experts）块、可选的 DSA indexer，并用 Manifold-constrained Hyper-Connections（mHC）替代标准残差连接：残差流被扩展为 `hc_mult` 条并行流，由 Sinkhorn-Knopp 投影生成的、依赖输入的 doubly-stochastic 矩阵进行混合。

说明：

- mHC 模式（`hc_mult > 1`）要求 `bfloat16`，暂不支持 pipeline parallelism；否则插件会给出明确报错。
- 同时支持 DSA（存在 `index_topk`/`index_n_heads`）和非 DSA 变体。
- 使用旧字段 `rope_scaling` 描述 RoPE 的配置会自动转换。

## 安装

请先安装 vLLM，再将本包装到**同一个 Python 环境**中。建议使用 editable 安装，因为 vLLM 通过 `vllm.general_plugins` entry-point 元数据发现插件。

```bash
pip install -e . --no-deps
```

`--no-deps` 可避免插件替换环境中已经选好的 vLLM 版本。安装后确认 entry point 对启动 vLLM 的解释器可见：

```bash
python -c "from importlib.metadata import entry_points; \
print([(e.name, e.value) for e in entry_points(group='vllm.general_plugins')])"
```

输出中应包含：

```
('xing4_0', 'vllm_xing4_plugin.xing4_0:register')
('xing4_1_preview', 'vllm_xing4_plugin.xing4_1.preview:register')
('xing4_1_flash', 'vllm_xing4_plugin.xing4_1.flash:register')
```

仅将 `src/` 加入 `PYTHONPATH` **不足以**让 vLLM 正常发现插件，因为 entry point 来自已安装包的元数据。

## 使用

完整启动命令示例（以 Xing4.1-Flash 为例；启动 Xing4_0 或 Xing4.1-Preview 时只需替换 `MODEL_PATH` 和 `--served-model-name`）：

```bash
MODEL_PATH=/path/to/xing4.1-flash

vllm serve "${MODEL_PATH}" \
  --served-model-name xing4_1_flash \
  --tensor-parallel-size 8 \
  --max-num-seqs 32 \
  --max-model-len 262144 \
  --gpu-memory-utilization 0.85 \
  --dtype bfloat16 \
  --trust-remote-code \
  --tokenizer-mode hf \
  --enable-auto-tool-choice \
  --reasoning-parser xing4_0 \
  --tool-call-parser xing4_0 \
  --default-chat-template-kwargs '{"enable_thinking": true}' \
  --host 0.0.0.0 \
  --port 8000
```

说明：

- `xing4_0` 是稳定的 Xing4 系列 parser 名称，三个 entry point 都注册了它；也可以使用 `xing4_1_preview` 或 `xing4_1_flash`。
- `--tokenizer-mode hf` 使用权重目录自带的 tokenizer 和 chat template；如需覆盖模板，可加 `--chat-template /path/to/chat_template.jinja`。
- `--default-chat-template-kwargs '{"enable_thinking": true}'` 对 Xing4_0 是必需的；Xing4.1-Preview 和 Xing4.1-Flash 默认开启 thinking，该参数可省略（保留也兼容）。
- `--tensor-parallel-size`、`--max-num-seqs`、`--max-model-len`、`--gpu-memory-utilization` 请按实际硬件调整。

MTP 投机解码（当权重包含 MTP 层时）。`deepseek_mtp` 是 vLLM 内部对 MTP 风格 draft 模型的方法名；Xing4_0 使用相同的 MTP 架构，因此需要填写这个标识：

```bash
vllm serve /path/to/xing4_0-model \
  --trust-remote-code \
  --speculative-config '{"method": "deepseek_mtp", "model": "/path/to/xing4_0-model"}'
```

服务启动时，可在日志中查找插件的注册信息：

```
vllm-xing4-plugin[xing4_0]: registered Xing4_0ForCausalLM -> ...
```

如果 vLLM 已内置提供 `Xing4_0ForCausalLM`，插件会打印 stand-down 日志并保留内置实现。若需强制使用插件中的 vendored 实现，可设置：

```bash
XING4_0_PLUGIN_OVERRIDE=1 vllm serve /path/to/xing4_0-model ...
```

## Reasoning 格式

chat template 会通过 `add_generation_prompt` 将 think 起始标记写入 prompt，模型本身不会再次输出该标记。因此生成结果形如：

- 开启 thinking：`<think>reasoning` ... `</think>` `content`
- 关闭 thinking（通过 `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`）：纯 content，无任何标记

## Tool-call 格式

工具调用包含在模型的工具调用哨兵标签中（`<tool_call>` ... `</tool_call>`，对应 `vllm_xing4_plugin.parsers.tool_call` 中的 `TOOL_START_TOKEN` / `TOOL_END_TOKEN`）。支持三种 payload 形式：

1. JSON：`{"name": "func", "arguments": {...}}`
2. name + JSON 参数：`func{"arguments": {...}}`
3. tag 格式：

```
func
<param_key>arg1</param_key>
<param_value>value1</param_value>
...
```

在 tool schema 中声明为 integer/number/boolean/JSON 的参数值会转换成对应的 JSON 类型；声明为 string 的参数值保持原样。

默认情况下，如果调用的函数名不在请求的 `tools` 列表中，该调用会被跳过并打印 warning。设置 `XING4_0_FORWARD_UNKNOWN_TOOLS=1` 后，这类调用会连同解析出的参数一起转发给客户端。函数名为空的调用在流式和非流式响应中都会被跳过。

## 插件加载与白名单

除非设置了 `VLLM_PLUGINS` 白名单，否则 vLLM 会自动加载 general plugins。使用白名单时，请填写所服务权重对应的 entry-point 名称（`xing4_0`、`xing4_1_preview` 或 `xing4_1_flash`）：

```bash
VLLM_PLUGINS=xing4_0 vllm serve /path/to/xing4_0-model ...
VLLM_PLUGINS=xing4_1_flash vllm serve /path/to/xing4_1-flash-model ...
```

## 兼容性与维护

模型实现依赖 vLLM 内部运行时层 API。每个版本模块中的 `TESTED_VLLM` 记录了该实现测试时对应的 vLLM 版本。升级 vLLM 时请重新测试插件；如果内部 API 发生变化，需要重新 vendor 模型文件。插件在注册时会同时打印测试过的 vLLM 版本和当前运行版本，便于在服务日志中发现版本漂移。

所有 vendored import 已针对上游 `main` 的 `f147949be8b9e576f80133bee01e717ee7c5db0e`（2026-10）重新审计；唯一发现的变化是 `make_tool_call_id` 移至 `vllm.renderers.chat_utils`，已在 `parsers/tool_call.py` 中用双路径 import 处理，因此插件同时兼容 vendored 基线版本和当前上游 `main` / nightly。仍建议在目标镜像中使用最新 nightly 跑生产流量前先执行 smoke tests。

兼容性补丁统一放在 `vllm_xing4_plugin.common.patches`：

- `SpeculativeConfig.hf_config_override`：将厂商 MTP draft 配置（`xing4_0`、`Xing4.1-Preview`）映射到 vLLM 的 `deepseek_mtp` 方法路径；
- 模型架构转换器的 MLA 识别：对携带 `kv_lora_rank` 的 Xing4 配置返回 `True`，从而启用 MLA attention 并推导正确的 `head_size`（`kv_lora_rank + qk_rope_head_dim`）；
- rotary embedding（`forward_cuda`）：支持 DSA indexer 路径的 query-only RoPE；
- Xing 系列 reasoning parser 默认开启 `enable_thinking`。

所有包装函数对其他模型类型都会委托给原始实现。

## 测试

插件 smoke tests 不需要 GPU 或模型权重。在测试环境中安装插件后执行：

```bash
python -m pytest tests/xing4_0/test_smoke.py tests/xing4_1 -q
```

测试覆盖公开注册 entry point、兼容性补丁，以及完整的 reasoning / tool-call 提取流程。

## 项目结构

```
xing4-vllm-plugin/
+-- src/vllm_xing4_plugin/
|   +-- __init__.py                  # 仅包元数据
|   +-- common/
|   |   +-- registry.py              # config / parser 注册辅助
|   |   +-- patches.py               # 共享 vLLM 兼容补丁
|   +-- parsers/
|   |   +-- reasoning.py             # 共享 Xing4 reasoning parser
|   |   +-- tool_call.py             # 共享 Xing4 tool-call parser
|   +-- xing4_0/
|   |   +-- __init__.py              # xing4_0 register() 入口
|   |   +-- model.py                 # vendored Xing4_0 模型
|   +-- xing4_1/
|       +-- preview.py               # Xing4.1-Preview 兼容
|       +-- flash.py                 # Xing4.1-Flash 兼容
|       +-- flash_config.py          # Xing4_1FlashConfig
+-- tests/
|   +-- xing4_0/test_smoke.py
|   +-- xing4_1/test_preview.py
|   +-- xing4_1/test_flash.py
+-- pyproject.toml
```

## License

Apache-2.0。vendored 的 vLLM 实现保留其上游版权声明。

### 引用
如果觉得本项目对你有帮助，欢迎引用：


```
@misc{lab2026telechatxing4advancingfrontier,
      title={TeleChat to Xing4: Advancing Frontier Agentic Models on Domestic Chips and Frameworks}, 
      author={Xingchen AGI Lab and Baotian Hu and Bingkai Yang and Boyang Wang and Changzai Pan and Chao Lyu and Chao Wang and Chen Li and Chenshuo Pan and Chenyu Lin and Chenyuan Zhang and Chongming Liu and Dawei Fan and Di Wu and Dong Guo and Dong Li and Dongfang Li and Enlin Liu and Fanye Xiao and Fengkai Li and Fubei Yao and Gang Lin and Han Gao and Hanming Wu and Haowei He and Huapeng Liu and Hua Wang and Huinan Xu and Jiahong Xiong and Jiaxin Peng and Jianxiang Ma and Jianxing Zhuge and Jie Zhang and Ji Xiong and Jinglin Chen and Jingqi Li and Jingxuan Li and Jiwang Ye and Junchen Li and Junbiao Li and Junyang Wu and Kaidong Yu and Kaipeng Jia and Kehai Chen and Kuai Li and Laobin Liu and Lei Li and Libo Qin and Lingling Shi and Luwen Pu and Menghao Xu and Mengjiao Bao and Mengqi Chen and Min Zhang and Mingrui Wang and Naying Wang and Peicong Han and Peiming Guo and Pengfei Li and Qiang Feng and Qi Wang and Qingjun Zhu and Qingli Li and Qitai Ding and Qiyi Xie and Quanchao Zhao and Rongbao Han and Rui Xue and Ruiyu Fang and Ruiting Song and Shijie Li and Shiquan Wang and Shuangyong Song and Sishi Xiong and Teng Su and Wankang Bao and Weijie Zhang and Wei Mao and Weiwei Fu and Weiyang Huang and Wenmin Deng and Wenqing Hu and Wujie Zhong and Xi Yu and Xiaohui Hu and Xiaomin Fang and Xiaomeng Huang and Xiaoqiong Shi and Xiaotong Shang and Xiaoyu Li and Xinglei Xu and Xin Jiang and Xin Wang and Xin Zhang and Xinzhang Liu and Xue Liu and Xuefeng Bai and Xuewei He and Yahan Li and Yanhan Zhang and Yanlei Xue and Yanzhang Wu and Yang Yu and Yi Liu and Yin Zhang and Yingyan Li and Yitong Yao and Yixuan Li and Yongqiang Xia and Yongxiang Li and Yinzhou Zhu and Yu Zhao and Yuhao Jiang and Yunpeng Zhang and Yuting Lin and Yuxuan Wu and Yuyao Huang and Yuyi Wang and Zebo Peng and Zhenwu Pei and Zhenxiong Li and Zhao Wang and Zhaoxi Zhang and Zhihao Yang and Zhiqiang Dong and Zhiwei Yan and Zhilong Lu and Zhonghao Guo and Zhongheng Wu and Zhongjiang He and Zhongqiu Li and Zhu Yuan and Zhuoru Jiang and Zhuoyi Wei and Zijia Guo and Zilu Huang and Zhipeng Guo and Zirui Li and Zihan Wang},
      year={2026},
      eprint={2611.22115},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2611.22115}, 
}

@misc{liu2025trainingreporttelechat3moe,
      title={Training Report of TeleChat3-MoE}, 
      author={Xinzhang Liu and Chao Wang and Zhihao Yang and Zhuo Jiang and Xuncheng Zhao and Haoran Wang and Lei Li and Dongdong He and Luobin Liu and Kaizhe Yuan and Han Gao and Zihan Wang and Yitong Yao and Sishi Xiong and Wenmin Deng and Haowei He and Kaidong Yu and Yu Zhao and Ruiyu Fang and Yuhao Jiang and Yingyan Li and Xiaohui Hu and Xi Yu and Jingqi Li and Yanwei Liu and Qingli Li and Xinyu Shi and Junhao Niu and Chengnuo Huang and Yao Xiao and Ruiwen Wang and Fengkai Li and Luwen Pu and Kaipeng Jia and Fubei Yao and Yuyao Huang and Xuewei He and Zhuoru Jiang and Ruiting Song and Rui Xue and Qiyi Xie and Jie Zhang and Zilu Huang and Zhaoxi Zhang and Zhilong Lu and Yanhan Zhang and Yin Zhang and Yanlei Xue and Zhu Yuan and Teng Su and Xin Jiang and Shuangyong Song and Yongxiang Li and Xuelong Li},
      year={2025},
      eprint={2512.24157},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2512.24157}, 
}

@misc{wang2025technicalreporttelechat2telechat25,
      title={Technical Report of TeleChat2, TeleChat2.5 and T1}, 
      author={Zihan Wang and Xinzhang Liu and Yitong Yao and Chao Wang and Yu Zhao and Zhihao Yang and Wenmin Deng and Kaipeng Jia and Jiaxin Peng and Yuyao Huang and Sishi Xiong and Zhuo Jiang and Kaidong Yu and Xiaohui Hu and Fubei Yao and Ruiyu Fang and Zhuoru Jiang and Ruiting Song and Qiyi Xie and Rui Xue and Xuewei He and Yanlei Xue and Zhu Yuan and Zhaoxi Zhang and Zilu Huang and Shiquan Wang and Xin Wang and Hanming Wu and Mingyuan Wang and Xufeng Zhan and Yuhan Sun and Zhaohu Xing and Yuhao Jiang and Bingkai Yang and Shuangyong Song and Yongxiang Li and Zhongjiang He and Xuelong Li},
      year={2025},
      eprint={2507.18013},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2507.18013}, 
}
```
