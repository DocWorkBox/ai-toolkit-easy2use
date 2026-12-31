// UI entries (training form + Generate page) for the models this package
// registers in AI_TOOLKIT_MODELS. Loaded at runtime by the UI, not bundled:
// see ui/src/extensions/README.md for the convention and the allowed imports.
import type { ModelArch } from "@/app/jobs/new/options";
import {
  defaultSampleConfig,
  defaultQwen25OmniSampleConfig,
} from "@/helpers/defaultSamples";

const defaultNameOrPath = "";

export const AI_TOOLKIT_UI_MODELS: ModelArch[] = [
  {
    name: "qwen25_omni",
    label: "Qwen2.5-Omni",
    group: "llm",
    defaults: {
      // default updates when [selected, unselected] in the UI
      "config.process[0].model.name_or_path": [
        "/model/HuggingFace/ai-toolkit/Qwen2.5-Omni-7B/qwen2_5_omni_7b_convrot8.safetensors",
        defaultNameOrPath,
      ],
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.quantize_te": [false, false],
      "config.process[0].model.low_vram": [false, false],
      // the single-file thinker ships convrot8 layers; requesting convrot8 keeps them as-is
      "config.process[0].model.qtype": ["convrot8", "qfloat8"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].train.batch_size": [1, 1],
      "config.process[0].sample": [
        defaultQwen25OmniSampleConfig,
        defaultSampleConfig,
      ],
      // media is encoded on the GPU per step; the cache is optional and large (~54 MB per 300 s of audio)
      "config.process[0].datasets[x].cache_latents_to_disk": [false, true],
      "config.process[0].datasets[x].resolution": [[512], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      "config.process[0].datasets[x].caption_dropout_rate": [0, 0.05],
      "config.process[0].model.model_kwargs": [
        { instruction: "Describe this in detail." },
        {},
      ],
    },
    disableSections: [
      "network.conv",
      "trigger_word",
      "train.diff_output_preservation",
      "train.blank_prompt_preservation",
      "train.unload_text_encoder",
      "slider",
    ],
    additionalSections: [
      "model.model_kwargs.instruction",
      "sample.ctrl_img",
      "datasets.num_frames",
    ],
    modelNotes: (
      <div className="space-y-2">
        <p>
          Qwen2.5-Omni 7B Thinker 作为文本生成模型使用：输入音频、图片或视频，
          输出文本。每条数据由媒体文件（mp3、wav、flac、ogg、jpg、png、webp、
          mp4 等）及其同名打标文件组成，打标文本就是模型要学习生成的目标。
          同一个数据集可以混合三类媒体。帧数大于 1 时视频按画面帧读取，
          不读取视频音轨。
        </p>
        <p>
          <code>model_kwargs.instruction</code> 是每条训练数据使用的用户指令；
          用训练后的 LoRA 打标时应使用相同措辞。采样时每条提示词对应一个媒体文件，
          生成文本保存为 .txt 文件。
        </p>
        <p>
          每一步都会由冻结的音频和视觉编码器在 GPU 上编码媒体，因此可以关闭磁盘潜变量缓存
          （300 秒音频的缓存约为 54 MB）。批大小固定为 1，LoRA 只训练文本堆栈。
          重点观察 <code>loss/ce</code>，它是打标文本的下一 Token 交叉熵损失。
        </p>
      </div>
    ),
  },
  {
    name: "qwen35",
    label: "Qwen3.5",
    group: "llm",
    defaults: {
      // default updates when [selected, unselected] in the UI
      "config.process[0].model.name_or_path": [
        "Comfy-Org/Qwen3.5/text_encoders/qwen3.5_9b_int8_convrot.safetensors",
        defaultNameOrPath,
      ],
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.quantize_te": [false, false],
      "config.process[0].model.low_vram": [false, false],
      // the int8 / W4A8 ComfyUI files keep their layers as-is; the bf16 files are quantized to this on load
      "config.process[0].model.qtype": ["convrot8", "qfloat8"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].train.batch_size": [1, 1],
      "config.process[0].sample": [
        defaultQwen25OmniSampleConfig,
        defaultSampleConfig,
      ],
      // media is encoded on the GPU per step; the cache is optional
      "config.process[0].datasets[x].cache_latents_to_disk": [false, true],
      "config.process[0].datasets[x].resolution": [[1024], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      "config.process[0].datasets[x].caption_dropout_rate": [0, 0.05],
      "config.process[0].model.model_kwargs": [
        { instruction: "Describe this in detail." },
        {},
      ],
    },
    disableSections: [
      "network.conv",
      "trigger_word",
      "train.diff_output_preservation",
      "train.blank_prompt_preservation",
      "train.unload_text_encoder",
      "slider",
    ],
    additionalSections: [
      "model.model_kwargs.instruction",
      "sample.ctrl_img",
      "datasets.num_frames",
    ],
    modelNotes: (
      <div className="space-y-2">
        <p>
          Qwen3.5 (2B, 4B or 9B) as a text-generating vision-language model:
          image or video in, text out. Same architecture and training path as
          Qwen3.8. Each dataset item is a media file (jpg, png, webp, mp4, ...)
          with a caption file next to it; the caption is the text the model
          learns to produce for that media. Video files are used when Num
          Frames is above 1 and are seen as frames only (no audio).
        </p>
        <p>
          Name or Path takes any file from Comfy-Org/Qwen3.5/text_encoders:{" "}
          <code>qwen3.5_9b_int8_convrot</code> (default, about 10 GB),{" "}
          <code>qwen3.5_9b_w4a8_gptq</code> (about 7 GB) or{" "}
          <code>qwen3.5_2b_bf16</code> / <code>qwen3.5_4b_bf16</code> /{" "}
          <code>qwen3.5_9b_bf16</code>. The quantized files run in their own
          format; the bf16 files are quantized to the selected type on load
          (turn Quantize off to keep them in bf16). Generation uses the MTP draft
          head for speculative decoding (<code>model_kwargs.mtp_depth</code>,
          default 3) and CUDA-graph decode steps.
        </p>
        <p>
          The instruction in <code>model_kwargs.instruction</code> is the user
          turn for every training item; use the same wording when captioning
          with the trained LoRA. Thinking mode is off by default
          (<code>model_kwargs.enable_thinking</code>). Batch size is 1; the LoRA
          trains the text stack only. Watch <code>loss/ce</code>: next-token
          cross-entropy on the caption.
        </p>
      </div>
    ),
  },
  {
    name: "qwen38",
    label: "Qwen3.8 27B",
    group: "llm",
    defaults: {
      // default updates when [selected, unselected] in the UI
      "config.process[0].model.name_or_path": [
        "/model/ModelScope/Comfy-Org/Qwen3.8-27B/text_encoders/qwen3.8_27b_w4a8.safetensors",
        defaultNameOrPath,
      ],
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.quantize_te": [false, false],
      "config.process[0].model.low_vram": [false, false],
      // the ComfyUI file ships W4A8 (int4 codebook weights, int8 activations); requesting it keeps the layers as-is
      "config.process[0].model.qtype": ["convrotw4a8", "qfloat8"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].train.batch_size": [1, 1],
      "config.process[0].sample": [
        defaultQwen25OmniSampleConfig,
        defaultSampleConfig,
      ],
      // media is encoded on the GPU per step; the cache is optional
      "config.process[0].datasets[x].cache_latents_to_disk": [false, true],
      "config.process[0].datasets[x].resolution": [[1024], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      "config.process[0].datasets[x].caption_dropout_rate": [0, 0.05],
      "config.process[0].model.model_kwargs": [
        { instruction: "Describe this in detail." },
        {},
      ],
    },
    disableSections: [
      "network.conv",
      "trigger_word",
      "train.diff_output_preservation",
      "train.blank_prompt_preservation",
      "train.unload_text_encoder",
      "slider",
    ],
    additionalSections: [
      "model.model_kwargs.instruction",
      "sample.ctrl_img",
      "datasets.num_frames",
    ],
    modelNotes: (
      <div className="space-y-2">
        <p>
          Qwen3.8 27B 是输入图片或视频、输出文本的视觉语言模型。每条数据包含一个媒体文件
          （jpg、png、webp、mp4 等）及其同名打标文件，打标内容就是模型要学习生成的目标文本。
          帧数大于 1 时使用视频输入，只读取视频帧，不包含音频。
        </p>
        <p>
          默认使用 ComfyUI W4A8 权重（4 位码本权重、8 位激活，约 17 GB），并保留该量化格式运行。
          生成时使用融合 int4 解码内核，训练时使用 int8 Tensor Core 矩阵乘法。
          生成采用模型的 MTP 草稿头进行推测解码（<code>model_kwargs.mtp_depth</code>，默认 3），
          并使用 CUDA 图加速解码步骤。
        </p>
        <p>
          <code>model_kwargs.instruction</code> 是每条训练数据的用户指令，使用训练后的 LoRA 打标时
          应保持相同措辞。思考模式默认关闭（<code>model_kwargs.enable_thinking</code>）。
          批大小为 1，LoRA 只训练文本部分；<code>loss/ce</code> 表示打标文本的下一个 token 交叉熵损失。
        </p>
      </div>
    ),
  },
  {
    name: "qwen4",
    label: "Qwen4 35B-A3B",
    group: "llm",
    defaults: {
      // default updates when [selected, unselected] in the UI
      "config.process[0].model.name_or_path": [
        "ai-toolkit/Qwen4-35B-A3B/text_encoders/qwen4_35b_a3b_w4a8.safetensors",
        defaultNameOrPath,
      ],
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.quantize_te": [false, false],
      "config.process[0].model.low_vram": [false, false],
      // the file is already W4A8 (int4 codebook weights and expert banks, int8 activations)
      "config.process[0].model.qtype": ["convrotw4a8", "qfloat8"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].train.batch_size": [1, 1],
      "config.process[0].sample": [
        defaultQwen25OmniSampleConfig,
        defaultSampleConfig,
      ],
      // media is encoded on the GPU per step; the cache is optional
      "config.process[0].datasets[x].cache_latents_to_disk": [false, true],
      "config.process[0].datasets[x].resolution": [[1024], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      "config.process[0].datasets[x].caption_dropout_rate": [0, 0.05],
      "config.process[0].model.model_kwargs": [
        { instruction: "Describe this in detail." },
        {},
      ],
    },
    disableSections: [
      "network.conv",
      "trigger_word",
      "train.diff_output_preservation",
      "train.blank_prompt_preservation",
      "train.unload_text_encoder",
      "slider",
    ],
    additionalSections: [
      "model.model_kwargs.instruction",
      "sample.ctrl_img",
      "datasets.num_frames",
    ],
    modelNotes: (
      <div className="space-y-2">
        <p>
          Qwen4 35B-A3B 是混合专家视觉语言模型，总参数量为 35B，每个 token 约激活 3B 参数。
          每个图片或视频文件旁的同名打标文件就是模型要学习生成的文本。帧数大于 1 时才使用视频，只读取画面，不读取音频。
        </p>
        <p>
          默认使用约 43 GB 的 ComfyUI 格式 W4A8 权重（4 位码本权重和专家参数，8 位激活值）。
          首次使用时下载到 <code>text_encoders/qwen4_35b_a3b_w4a8.safetensors</code>。
          生成时使用 MTP 推测解码和 CUDA 图，<code>model_kwargs.mtp_depth</code> 默认为 2。
        </p>
        <p>
          <code>model_kwargs.instruction</code> 是每个训练样本的用户指令，使用训练好的 LoRA 打标时请保持一致。
          思考模式（<code>model_kwargs.enable_thinking</code>）默认关闭。批大小为 1，
          LoRA 仅训练文本网络的投影层，路由专家参数保持冻结。<code>loss/ce</code> 表示打标文本的下一个 token 预测交叉熵。
        </p>
      </div>
    ),
  },
  {
    name: "muse_glimmer",
    label: "Muse Glimmer 1.5 30B",
    group: "llm",
    defaults: {
      // default updates when [selected, unselected] in the UI
      "config.process[0].model.name_or_path": [
        "ai-toolkit/Muse-Glimmer-1.5-30B/text_encoders/muse_glimmer_1.5_30b_w4a8.safetensors",
        defaultNameOrPath,
      ],
      "config.process[0].model.quantize": [true, false],
      "config.process[0].model.quantize_te": [false, false],
      "config.process[0].model.low_vram": [false, false],
      // the default file is W4A8 (int4 codebook weights, int8 activations); requesting it keeps the layers as-is
      "config.process[0].model.qtype": ["convrotw4a8", "qfloat8"],
      "config.process[0].train.unload_text_encoder": [false, false],
      "config.process[0].train.noise_scheduler": ["flowmatch", "flowmatch"],
      "config.process[0].train.batch_size": [1, 1],
      "config.process[0].sample": [
        defaultQwen25OmniSampleConfig,
        defaultSampleConfig,
      ],
      // media is encoded on the GPU per step; the cache is optional
      "config.process[0].datasets[x].cache_latents_to_disk": [false, true],
      "config.process[0].datasets[x].resolution": [[1024], [512, 768, 1024]],
      // the caption is the training target; a blank one trains nothing
      "config.process[0].datasets[x].caption_dropout_rate": [0, 0.05],
      "config.process[0].model.model_kwargs": [
        { instruction: "Describe this in detail." },
        {},
      ],
    },
    disableSections: [
      "network.conv",
      "trigger_word",
      "train.diff_output_preservation",
      "train.blank_prompt_preservation",
      "train.unload_text_encoder",
      "slider",
    ],
    additionalSections: [
      "model.model_kwargs.instruction",
      "sample.ctrl_img",
      "datasets.num_frames",
    ],
    modelNotes: (
      <div className="space-y-2">
        <p>
          Muse Glimmer 1.5 30B 根据图片或视频生成文本。每个媒体文件旁的同名打标文件就是模型要学习生成的文本。
          帧数大于 1 时才使用视频，每秒提取 2 帧，不读取音频。
        </p>
        <p>
          默认使用约 20 GB 的 W4A8 单文件权重（4 位码本权重，8 位激活值），兼容 ComfyUI。
          采样时使用内置的 DFlash 草稿模型进行推测解码，并使用 CUDA 图。
          <code>model_kwargs.mtp_depth</code> 控制每步预测的候选 token 数，默认为 7。
        </p>
        <p>
          <code>model_kwargs.instruction</code> 是每个训练样本的用户指令，使用训练好的 LoRA 打标时请保持一致。
          思考模式（<code>model_kwargs.enable_thinking</code>）默认关闭。批大小为 1，LoRA 只训练文本网络。
          <code>loss/ce</code> 表示打标文本的下一个 token 预测交叉熵。
        </p>
      </div>
    ),
  },
];
