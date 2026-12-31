import React from 'react';
import { ConfigDoc } from '@/types';
import { IoFlaskSharp } from 'react-icons/io5';

const docs: { [key: string]: ConfigDoc } = {
  'config.name': {
    title: '训练名称',
    description: (
      <>
        训练任务的名称。用于标识任务并作为最终模型文件名的一部分。必须唯一，仅允许字母、数字、下划线和短横线，不允许空格或特殊字符。
      </>
    ),
  },
  gpuids: {
    title: 'GPU 编号',
    description: (
      <>
        训练所使用的 GPU 编号。目前 UI 每个任务仅支持选择一个 GPU，但可以并行启动多个任务分别使用不同的 GPU。
      </>
    ),
  },
  'config.process[0].trigger_word': {
    title: '触发词',
    description: (
      <>
        可选：用于触发你训练概念或角色的词或标记。
        <br />
        <br />
        当启用触发词时，如果数据集字幕未包含触发词，系统会自动在字幕开头加入触发词；若无字幕，将仅使用触发词作为字幕。若希望在不同位置使用触发词，可在字幕中使用占位符{' '}
        <code>{'[trigger]'}</code>，系统会自动替换为你的触发词。
        <br />
        <br />
        可为每个数据集单独设置触发词，优先于全局触发词。对于正则化数据集，全局触发词只替换已有的{' '}
        <code>{'[trigger]'}</code> 占位符。要自动添加触发词，请在该数据集上单独设置。
        <br />
        <br />
        触发词不会自动加到测试提示词中，请手动添加或同样使用{' '}
        <code>{'[trigger]'}</code> 作为占位符。
      </>
    ),
  },
  'config.process[0].model.name_or_path': {
    title: '名称或路径',
    description: (
      <>
        HuggingFace 上 diffusers 仓库名，或本地基础模型的文件夹路径。多数模型需要使用 diffusers 格式的文件夹；部分模型（如 SDXL、SD1）可填入整合的 safetensors 检查点路径。
      </>
    ),
  },
  'config.process[0].model.assistant_lora_path': {
    title: '训练适配器路径',
    description: (
      <>
        用于辅助训练的 LoRA 适配器文件路径。适配器会在训练过程中保持冻结，用来调整基础模型的训练分布，
        不会写入最终训练得到的 LoRA；生成采样预览时也会自动关闭。
      </>
    ),
  },
  'config.process[0].model.arch': {
    title: '模型架构',
    description: (
      <>
        选择训练所用的基础模型架构，会影响可配置项与训练流程。例如图像、视频、编辑模型的架构不同。
      </>
    ),
  },
  'model.low_vram': {
    title: '低显存',
    description: (
      <>
        启用后以更保守的显存占用进行训练，适合显存较小的显卡。可能降低训练速度但提高稳定性。
      </>
    ),
  },
  'model.sample_staged_offloading': {
    title: '采样分阶段装卸（实验）',
    description: (
      <>
        整批提示词先逐条编码，再逐张去噪，最后逐张 VAE 解码，减少重复装卸；带参考图时先集中编码参考图。
        中间结果暂存 CPU 内存，不是多图并发；整批去噪完成后才开始输出图片。各阶段显示进度。
        结束后恢复原有模型状态。默认关闭，批次越大占用的 CPU 内存越多。
        可与层级卸载同时开启，保留其卸载比例和逐层加载机制；暂不支持与模型编译同时开启。
      </>
    ),
  },
  'model.layer_offloading_transformer_percent': {
    title: 'Transformer 卸载百分比',
    description: (
      <>
        设置将 Transformer 层权重卸载到 CPU 内存的比例（0–100%）。卸载越多显存占用越少，但训练速度可能下降。
      </>
    ),
  },
  'model.layer_offloading_text_encoder_percent': {
    title: '文本编码器卸载百分比',
    description: (
      <>
        设置将文本编码器权重卸载到 CPU 内存的比例（0–100%）。用于进一步降低显存占用。
      </>
    ),
  },
  'config.process[0].network.type': {
    title: '目标类型',
    description: (
      <>
        训练目标网络类型，常见为 LoRA 或 LoKr。不同类型会影响参数含义与导出格式。
      </>
    ),
  },
  'config.process[0].network.lokr_factor': {
    title: 'LoKr 因子',
    description: (
      <>
        LoKr 的因子设置，影响参数分解与容量。-1 表示自动选择。
      </>
    ),
  },
  'config.process[0].network.linear': {
    title: '线性秩',
    description: (
      <>
        LoRA 的线性层秩（rank），数值越大容量越高但显存与训练难度也增加。
      </>
    ),
  },
  'config.process[0].network.conv': {
    title: '卷积秩',
    description: (
      <>
        卷积分支的秩，控制卷积通道的低秩近似容量。可选项，按需调整。
      </>
    ),
  },
  'train.batch_size': {
    title: '批大小',
    description: (
      <>
        每步训练的样本数量。受显存影响，过大可能 OOM，过小训练不稳定。
      </>
    ),
  },
  'train.audio_loss_multiplier': {
    title: '音频损失倍率',
    description: (
      <>
        控制音频损失在总训练损失中的权重。默认值 1.0 表示按原始权重加入；设为 0 会忽略音频损失；数值越大，
        训练越侧重音频，但过高可能影响画面学习或导致训练不稳定。
      </>
    ),
  },
  'train.gradient_accumulation': {
    title: '梯度累计',
    description: (
      <>
        累计多次小批次的梯度再进行一次优化，相当于放大有效批大小以节省显存。
      </>
    ),
  },
  'train.steps': {
    title: '总步数',
    description: (
      <>
        总训练迭代步数。步数越多通常效果更好，但训练时间更长。
      </>
    ),
  },
  'train.optimizer': {
    title: '优化器',
    description: (
      <>
        选择参数更新算法，如 AdamW8Bit 或 Adafactor。不同优化器对显存与稳定性影响不同。
        <br />
        <br />
        Pulsar 为每个参数张量独立调整学习率。它根据最近多步的更新方向判断是否加速，
        并限制每行权重的更新幅度。触发限幅的行越多，学习率上调越慢。可从 1e-4 开始对比。
      </>
    ),
  },
  'train.lr': {
    title: '学习率',
    description: (
      <>
        控制参数更新的步幅。过大易发散，过小收敛慢。建议从 1e-4 等常用值起调。
      </>
    ),
  },
  'train.optimizer_params.weight_decay': {
    title: '权重衰减',
    description: (
      <>
        L2 正则项系数，抑制过拟合并提升泛化能力。通常与优化器搭配调整。
      </>
    ),
  },
  'train.timestep_type': {
    title: '时间步类型',
    description: (
      <>
        噪声时间步分布类型（Sigmoid/Linear/Shift/Weighted），影响训练采样策略与学习重点。
      </>
    ),
  },
  'train.content_or_style': {
    title: '时间步偏向',
    description: (
      <>
        训练偏向形体、结构（高噪声）或细节、纹理（低噪声），Balanced 表示均衡。
      </>
    ),
  },
  'train.loss_type': {
    title: '损失类型',
    description: (
      <>
        选择损失函数（MSE/MAE/Wavelet/Stepped Recovery），影响训练优化目标与收敛特性。
      </>
    ),
  },
  'datasets.trigger_word': {
    title: '数据集触发词',
    description: (
      <>
        只对当前数据集生效，留空时沿用输入框提示的全局触发词。单独设置后，打标中的{' '}
        <code>{'[trigger]'}</code> 会替换为该词。如果打标中没有这个词，系统会将它添加到开头，不再追加全局触发词。
        训练多个角色或概念时，可以为每个数据集指定不同的触发词。
        <br />
        <br />
        正则化数据集也会自动添加在此处设置的触发词。如果留空，全局触发词只替换已有的占位符。
        采样提示词中的 <code>{'[trigger]'}</code> 只代表全局触发词，要使用数据集触发词请直接写出该词。
      </>
    ),
  },
  'datasets.control_path': {
    title: '控制数据集',
    description: (
      <>
        控制数据集的文件名需要与训练数据集一一对应，形成成对文件。训练时这些图像作为控制/输入图像使用，
        控制图会自动缩放以匹配目标训练图像的尺寸。
      </>
    ),
  },
  'datasets.multi_control_paths': {
    title: '多控制数据集',
    description: (
      <>
        控制数据集的文件名需与训练数据集对应为成对文件，训练时作为控制/输入图像。
        <br />
        <br />
        多控制数据集会按列出的顺序依次应用所有控制图。如果模型不要求与目标图像保持相同长宽比（例如 Qwen/QIE-2509），
        则控制图不必与目标图像尺寸或比例一致，系统会自动缩放到更适合该模型/目标的分辨率。
      </>
    ),
  },
  'datasets.num_frames': {
    title: '帧数',
    description: (
      <>
        用于视频数据集：将每个视频压缩/抽取为固定帧数。如果是图像数据集请设为 1。纯视频数据集会按时间均匀抽帧。
        <br />
        <br />
        建议在训练前将视频剪裁到合适长度。以 Wan 为例，默认 16fps，81 帧约等于 5 秒视频，
        因此将视频统一到约 5 秒更利于训练稳定。
        <br />
        <br />
        示例：若设为 81，且数据集中两个视频分别为 2 秒与 90 秒，都会被均匀抽取为 81 帧，
        因此 2 秒视频看起来更慢，90 秒视频看起来更快。
      </>
    ),
  },
  'datasets.do_i2v': {
    title: '启用 I2V',
    description: (
      <>
        对同时支持 I2V（图到视频）与 T2V（文到视频）的模型，此选项将该数据集按 I2V 方式训练：
        会从视频中提取第一帧作为起始图像。未启用时，默认按 T2V 方式处理。
      </>
    ),
  },
  'datasets.do_audio': {
    title: '启用音频',
    description: (
      <>
        对于支持音频与视频的模型，此选项将从视频中加载音频并调整其大小以匹配视频序列。
        由于视频会被自动缩放，音频的音高可能会降低或升高以匹配视频的新速度。
        在训练之前准备好具有适当长度的数据集非常重要。
      </>
    ),
  },
  'datasets.audio_normalize': {
    title: '音频标准化',
    description: (
      <>
        加载音频时，此选项将音频音量标准化到最大峰值。如果你的数据集音频音量不一致，这很有用。
        警告：如果你有想要保留的完全静音片段，请勿使用此选项，因为它会提高这些片段的音量。
      </>
    ),
  },
  'datasets.audio_preserve_pitch': {
    title: '保持音高',
    description: (
      <>
        当加载音频以匹配请求的帧数时，如果长度与训练目标不匹配，此选项将保留音频的音高。
        建议使用与目标长度匹配的数据集，因为此选项可能会增加声音失真。
      </>
    ),
  },
  'datasets.flip': {
    title: '水平/垂直翻转',
    description: (
      <>
        可在训练时动态进行数据增强：按 x（水平）/y（垂直）方向翻转。翻转单一轴会有效扩大数据量（原图+翻转图）。
        需谨慎使用：例如人物上下颠倒或人脸左右互换可能破坏效果；文本翻转通常不可取。
        <br />
        <br />
        控制图也会按相同方式翻转以与训练图像逐像素对应。
      </>
    ),
  },
  'train.unload_text_encoder': {
    title: '卸载文本编码器',
    description: (
      <>
        启用后会缓存触发词与示例提示词，并将文本编码器从 GPU 卸载以节省显存。数据集中提供的字幕在训练时会被忽略。
      </>
    ),
  },
  'train.cache_text_embeddings': {
    title: '缓存文本嵌入',
    description: (
      <>
        <small>（实验性）</small>
        <br />
        该选项会预处理并将文本编码器生成的所有文本嵌入缓存到磁盘，同时把文本编码器从 GPU 卸载以降低显存占用。
        对会动态改变提示词的功能（例如触发词、字幕丢弃等）不适用。
      </>
    ),
  },
  'model.multistage': {
    title: 'Stages to Train',
    description: (
      <>
        Some models have multi stage networks that are trained and used separately in the denoising process. Most
        common, is to have 2 stages. One for high noise and one for low noise. You can choose to train both stages at
        once or train them separately. If trained at the same time, The trainer will alternate between training each
        model every so many steps and will output 2 different LoRAs. If you choose to train only one stage, the trainer
        will only train that stage and output a single LoRA.
      </>
    ),
  },
  'train.switch_boundary_every': {
    title: 'Switch Boundary Every',
    description: (
      <>
        When training a model with multiple stages, this setting controls how often the trainer will switch between
        training each stage.
        <br />
        <br />
        For low vram settings, the model not being trained will be unloaded from the gpu to save memory. This takes some
        time to do, so it is recommended to alternate less often when using low vram. A setting like 10 or 20 is
        recommended for low vram settings.
        <br />
        <br />
        The swap happens at the batch level, meaning it will swap between a gradient accumulation steps. To train both
        stages in a single step, set them to switch every 1 step and set gradient accumulation to 2.
      </>
    ),
  },
  'train.force_first_sample': {
    title: 'Force First Sample',
    description: (
      <>
        This option will force the trainer to generate samples when it starts. The trainer will normally only generate a
        first sample when nothing has been trained yet, but will not do a first sample when resuming from an existing
        checkpoint. This option forces a first sample every time the trainer is started. This can be useful if you have
        changed sample prompts and want to see the new prompts right away.
      </>
    ),
  },
  'model.layer_offloading': {
    title: (
      <>
        层级卸载{' '}
        <span className="text-yellow-500">
          ( <IoFlaskSharp className="inline text-yellow-500" name="Experimental" /> 实验性 )
        </span>
      </>
    ),
    description: (
      <>
        该功能基于{' '}
        <a className="text-blue-500" href="https://github.com/lodestone-rock/RamTorch" target="_blank">
          RamTorch
        </a>
        ，仍处于早期阶段，后续会频繁更新与调整，因此在不同版本间可能表现不一致，并且只适用于部分模型。
        <br />
        <br />
        层级卸载会使用 CPU 内存来承载模型的大部分权重，而不是使用 GPU 显存。这使得在较小显存的显卡上也能训练更大的模型（前提是拥有足够的 CPU 内存）。
        相比纯 GPU 显存训练，这种方式速度更慢，但 CPU 内存更便宜且可升级。仍然需要一定的 GPU 显存来保存优化器状态与 LoRA 权重，通常仍建议使用较大显存的显卡。
        <br />
        <br />
        你可以选择需要卸载的层所占的百分比。一般来说，为了性能更好，建议尽量少卸载（接近 0%）；如果内存不足，可以适当提高卸载比例。
      </>
    ),
  },
  'model.qie.match_target_res': {
    title: 'Match Target Res',
    description: (
      <>
        This setting will make the control images match the resolution of the target image. The official inference
        example for Qwen-Image-Edit-2509 feeds the control image is at 1MP resolution, no matter what size you are
        generating. Doing this makes training at lower res difficult because 1MP control images are fed in despite how
        large your target image is. Match Target Res will match the resolution of your target to feed in the control
        images allowing you to use less VRAM when training with smaller resolutions. You can still use different aspect
        ratios, the image will just be resizes to match the amount of pixels in the target image.
      </>
    ),
  },
  'train.diff_output_preservation': {
    title: '差异化输出保持',
    description: (
      <>
        差异化输出保持（DOP）用于在训练概念的同时保留其所属类别的知识。需要设置触发词以便将概念与类别区分开来。
        训练过程中会进行一次“先验预测”：禁用 LoRA，将提示词中的触发词替换为类别词（例如“photo of Alice”→“photo of woman”）。
        每一步除了正常训练外，还会基于该先验预测与类别提示执行一次额外训练，以帮助 LoRA 保持对类别的认知。
        这能提升概念的表现，并避免模型把同类对象都生成为同一个概念。
      </>
    ),
  },
  'train.blank_prompt_preservation': {
    title: '空提示词保持',
    description: (
      <>
        空提示词保持（BPP）用于在无提示词时保留模型的已有知识，提高灵活性与推理质量（尤其在使用 CFG 时）。
        训练每一步都会在禁用 LoRA、使用空提示词的情况下进行一次先验预测，并在额外的空提示训练步中将其作为目标，
        以保持模型在无提示时的泛化能力，避免过度拟合提示词。
      </>
    ),
  },
  'train.pool_datasets': {
    title: '合并数据集 Bucket',
    description: (
      <>
        默认关闭，仅在配置了大量数据集时有用。
        <br />
        <br />
        通常每个数据集会作为独立单元加载并维护自己的 Bucket，因此每个批次只来自一个数据集，
        每个数据集也会保留自己的加载线程。数据集较多时，不同文件夹的图片不会混入同一批次，
        加载线程数量也会随数据集数量增加。
        <br />
        <br />
        启用后，所有数据集会合并到一组共享 Bucket 中。来自不同文件夹、但落入同一 Bucket 的图片
        可以组成同一批次，并且整个池只使用一组加载线程。正则化数据集会单独合并，绝不会与训练数据集混合。
        <br />
        <br />
        每个数据集仍保留自己的设置，包括打标、控制图、重复次数、翻转、缩放和分辨率。无法组成同一批次的
        数据集配置（例如控制图数量不同、视频与图片混用或缓存方式不同）会自动分到池内不同的 Bucket。
        不同批大小的数据集将分别建池，每个批大小各自一个池。
      </>
    ),
  },
  'train.do_differential_guidance': {
    title: '差分引导',
    description: (
      <>
        差分引导会在训练期间放大模型预测与目标之间的差异，从而创建一个新的目标。差分引导强度将作为差异的乘数。这仍然是实验性功能，
        但在我的测试中，它能让模型训练得更快，并且在所有我尝试过的场景中学习细节的效果更好。
        <br />
        <br />
        核心思想是：普通训练会逐渐接近目标但实际上永远无法完全达到，因为它受到学习率的限制。使用差分引导，我们会将差异放大到超越实际目标的新目标，
        这样可以让模型学会达到或超越目标，而不是达不到目标。
        <br />
        <br />
        <img src="/imgs/diff_guidance_cn_clean.svg" alt="差分引导原理图" className="max-w-full mx-auto rounded-lg shadow-lg" />
      </>
    ),
  },
  'train.differential_guidance_scale': {
    title: '差分引导强度',
    description: (
      <>
        控制差分引导效果的强度系数。数值越大，模型预测与目标的差异放大效果越明显，训练时模型会更积极地学习达到或超越目标。
        <br />
        <br />
        推荐值：3.0（默认）
        <br />
        调整范围：0.5 - 10.0
        <br />
        <br />
        数值过高可能导致训练不稳定，建议从默认值开始，根据训练效果适当调整。
      </>
    ),
  },
  'train.do_signal_correction_noise': {
    title: '信号校正噪声',
    description: (
      <>
        训练时，系统先从噪声中减去一小部分目标图像的潜变量，再将噪声加入图像。
        这样会削弱输入中已有的图像信号，让模型在还原图像时更多地依靠自身预测。
        <br />
        <br />
        校正强度随时间步调整，在纯噪声时降为零，避免反转输入信号。默认强度为 0.1，
        过高可能导致颜色过饱和或训练不稳定。
      </>
    ),
  },
  'train.gradient_checkpointing': {
    title: '梯度检查点',
    description: (
      <>
        默认开启。前向传播时只保留部分中间结果，反向传播时重新计算其余结果，以减少训练的显存占用。
        <br />
        <br />
        重新计算会增加每步耗时。显存充足时可以关闭以提高训练速度；如果显存不足，请保持开启。
      </>
    ),
  },
  'dataset.num_repeats': {
    title: '重复次数',
    description: (
      <>
        重复次数允许您将数据集中的项目重复多次。当您使用多个数据集并希望平衡每个数据集的样本数量时，这非常有用。
        例如，如果您有一个包含10张图片的小数据集和一个包含100张图片的大数据集，您可以将小数据集设置为10次重复，
        使其有效地变成100张图片，从而使两个数据集在训练期间出现的频率相同。
      </>
    ),
  },
  'datasets.batch_size': {
    title: '数据集批次大小',
    description: (
      <>
        单独设置当前数据集每批读取的样本数量，用于覆盖训练设置中的全局批次大小。留空时使用全局值。
        此功能要求当前数据集启用分桶；使用自动帧数时必须设为 1。
      </>
    ),
  },
  'datasets.auto_frame_count': {
    title: '自动帧数',
    description: (
      <>
        启用后，不再使用固定的 num_frames，而是根据数据集中每个视频的长度自动确定训练帧数。
        这样可以在同一数据集中使用不同时长的视频，并按原始播放速度处理，不会加速或减速。
        长视频会占用更多显存，请谨慎添加。目前仅支持批量大小为 1。
      </>
    ),
  },
  'model.model_kwargs.kv_cache': {
    title: 'KV 缓存',
    description: (
      <>
        为支持的模型开启控制图 KV 缓存。开启后训练出来的 LoRA 推理时也需要开启，关闭训练的 LoRA 推理时也应关闭。
        这个选项不会改变训练速度；推理时控制图只需要处理一次，而不是每一步都重新处理，因此推理会明显加速。
      </>
    ),
  },
  'model.model_kwargs.instruction': {
    title: 'LLM 提示词',
    description: (
      <>
        训练时对每条数据发送给模型的用户指令，样本的打标文本会作为模型需要学习的回答。
        使用训练后的 LoRA 时应沿用相同措辞；采样提示词留空时也会使用这里的内容。
      </>
    ),
  },
  'train.do_guidance_loss': {
    title: '对比引导损失',
    description: (
      <>
        使用条件预测与无条件预测之间的差异来增强训练目标，帮助引导蒸馏模型避免在训练过程中失去引导能力。
      </>
    ),
  },
  'train.guidance_loss_target': {
    title: '引导损失目标',
    description: (
      <>
        设置对比引导损失的目标引导强度，用于控制条件预测相对于无条件预测的放大程度。
      </>
    ),
  },
  'datasets.caption_dropout_rate': {
    title: '打标丢弃率',
    description: (
      <>
        打标丢弃率表示每个训练步骤中，图片打标被丢弃（替换为空打标）的概率。例如设为 0.05，约有 5% 的训练步骤会丢弃打标。
        这样可以让模型学习训练概念时不过度依赖打标，并保留无提示词生成能力。设置了触发词时，丢弃打标后仍会保留触发词，
        使模型继续将样本与触发词关联。未设置触发词的图片，以及未单独设置触发词的正则化图片，丢弃打标后使用空白文本。
        <br />
        <br />
        缓存文本嵌入时也支持打标丢弃。系统会在正常嵌入之外，将丢弃后的打标嵌入（空白或仅触发词）一并缓存到磁盘，
        并在训练时按该概率随机替换。
      </>
    ),
  },
  'config.process[0].caption.video_fps': {
    title: '视频采样帧率',
    description: <>打标时每秒提取的视频帧数，不会修改原视频帧率。默认每秒 2 帧；提高数值可保留更多时序细节，但会增加视觉 token、显存占用和处理时间。</>,
  },
  'config.process[0].caption.mtp': {
    title: 'MTP 推测解码',
    description: <>使用模型的多 token 预测头或 DFlash 草稿模型先生成候选 token，再由模型验证，以减少逐 token 解码的开销。关闭后采用普通解码。</>,
  },
  'config.process[0].caption.mtp_depth': {
    title: 'MTP 草稿深度',
    description: <>每步预测的候选 token 数。Qwen3.5 和 Qwen3.8 默认 3，Qwen4 默认 2，Muse Glimmer 默认 7。更深的草稿可能减少验证轮数，但也增加计算开销，实际速度取决于候选 token 的接受率。</>,
  },
  'config.process[0].caption.cuda_graph': {
    title: 'CUDA 图解码',
    description: <>捕获并复用逐 token 解码的 GPU 操作，降低重复调度开销。关闭后使用普通即时执行，适合排查 CUDA Graph 相关问题。</>,
  },
  'config.process[0].caption.vision_bf16': {
    title: '视觉编码器使用 bf16',
    description: <>默认将视觉编码器权重解量化为 bf16，以减少 int8 激活对图像嵌入的数值偏差。其余文本模型仍保留所选量化格式。</>,
  },
  'config.process[0].caption.system_prompt': {
    title: '系统提示词',
    description: <>可选的系统级指令，用于约束模型角色、输出格式或语言。留空时不额外发送系统消息；每个文件的具体任务仍由打标提示词指定。</>,
  },
  'config.process[0].caption.caption_prompt': {
    title: '打标提示词',
    description: (
      <>
        每个文件发送给打标模型的指令。可以使用特殊占位符，在发送前按当前文件替换：
        <br />
        <br />
        <code>&lt;caption.ext&gt;</code>：插入媒体文件旁边、同名且扩展名为 ext 的文本文件内容。
        例如当前媒体为 <code>/data/subfolder/img01.webp</code> 时，<code>&lt;caption.json&gt;</code> 会插入
        <code>/data/subfolder/img01.json</code>，<code>&lt;caption.txt&gt;</code> 则插入 <code>img01.txt</code>。
        文件内容按原样作为纯文本插入，包括 JSON；文件不存在时，占位符替换为空。
        <br />
        <br />
        示例：<code>将下面的打标内容改写为一句话：&lt;caption.txt&gt;</code>
      </>
    ),
  },
  'config.process[0].caption.caption_grounding': {
    title: 'Caption Grounding',
    description: (
      <>
        Also records where the things named in the caption are in the image. After the caption is written, the model
        is asked a second time about the same image, with the caption&apos;s words numbered, and answers with a word
        range and a bounding box for each object or person the caption names.
        <br />
        <br />
        The caption file stays the plain caption. The boxes go in a second file next to it, named after the caption
        file: <code>img01.txt</code> gets <code>img01.boxes.txt</code>, <code>img01.caption</code> gets{' '}
        <code>img01.boxes.caption</code>. It has one line per located part of the caption:
        <br />
        <br />
        <code>[1, 2], [410, 80, 620, 260]</code>
        <br />
        <code>[5, 6], [50, 600, 480, 980], [520, 610, 940, 990]</code>
        <br />
        <br />
        Each line starts with a word range <code>[first, last]</code>: positions of the caption&apos;s words, split on
        spaces, counted from 0, both included (<code>[1, 2]</code> is &quot;blue bird&quot;). The lists after it are
        boxes <code>[x1, y1, x2, y2]</code> on a 0 to 1000 scale from the top left of the image. A range that names
        several things, like &quot;two people&quot;, has one box per thing. Scenery and anything that cannot be
        located is left out. A list of six or more numbers is a polygon{' '}
        <code>[x1, y1, x2, y2, x3, y3, ...]</code>: the captioner writes boxes only, polygons are drawn by hand in the
        dataset viewer.
        <br />
        <br />
        Images only: a video gets no boxes file. The second pass roughly doubles the time per image. Caption LoRAs and Thinking stay active during it; the system prompt is not used for it.
      </>
    ),
  },
  'config.process[0].caption.use_existing_caption': {
    title: 'Use Existing Caption',
    description: (
      <>
        Grounds the caption a file already has instead of writing a new one. For <code>/data/img01.webp</code> and
        Caption Extension <code>txt</code>, the text of <code>/data/img01.txt</code> is used as the caption, the
        caption prompt is skipped, and only the grounding pass runs. The caption file is left as it is and the boxes
        are saved next to it as <code>/data/img01.boxes.txt</code>.
        <br />
        <br />
        Without Recaption, an image that already has a boxes file is skipped, so a run only grounds the ones that are
        not grounded yet. With Recaption, every image is grounded again from its existing caption. A file with no
        caption, or an empty one, gets a new caption written and grounded as usual.
      </>
    ),
  },
  'config.process[0].caption.ground_again': {
    title: 'Ground Again',
    description: (
      <>
        Off: an image that already has a boxes file is skipped, so a run only grounds the ones that are not grounded
        yet. On: every image with a caption is grounded again and its boxes file is replaced.
        <br />
        <br />
        This captioner never writes captions. For <code>/data/img01.webp</code> and Caption Extension{' '}
        <code>txt</code> it reads the caption in <code>/data/img01.txt</code> and writes{' '}
        <code>/data/img01.boxes.txt</code> next to it. An image with no caption, or an empty one, is left out.
        <br />
        <br />
        The model is Ostris Caption Grounding 2B, downloaded to the models folder on first use. It is shown the image
        at up to 1024 x 1024 pixels and the caption with each word&apos;s position written before it (
        <code>0:A 1:blue 2:bird</code>), and answers in numbers only. A custom path can be another Qwen3.5 or
        Qwen3.8 27B model trained the same way; a stock model will not answer in the format this reads.
      </>
    ),
  },
};

export const getDoc = (key: string | null | undefined): ConfigDoc | null => {
  if (key && key in docs) {
    return docs[key];
  }
  return null;
};

export default docs;
