import React, { useEffect, useState } from 'react';
import { Plus, X } from 'lucide-react';
import LoraBrowserModal, { LoraPick } from '@/components/generate/LoraBrowserModal';
import {
  Checkbox,
  CreatableSelectInput,
  FormGroup,
  NumberInput,
  SelectInput,
  SliderInput,
  TextAreaInput,
  TextInput,
} from '@/components/formInputs';
import { CaptionJobConfig, CaptionLora } from '@/types';
import { handleCaptionerTypeChange } from '@/helpers/captionJobConfig';
import {
  batchSizeOptions,
  captionFormatOptions,
  captionerTypes,
  defaultQtype,
  groupedCaptionerTypes,
  maxNewTokensOptions,
  maxResOptions,
  mtpDepthOptions,
  quantizationOptions,
  videoFpsOptions,
} from '@/helpers/captionOptions';
import {
  buildCaptionPrompt,
  captionPromptTemplateOptions,
  captionTargetLanguageOptions,
  defaultCaptionPromptTemplate,
  defaultCaptionTargetLanguage,
} from '@/helpers/captionPrompts';
import { apiClient } from '@/utils/api';

type Props = {
  jobConfig: CaptionJobConfig;
  setJobConfig: (value: any, key?: string) => void;
  gpuIDs: string | null;
  setGpuIDs: (value: string | null) => void;
  gpuList: any;
  showGPUSelect: boolean;
};

const DEFAULT_API_CONCURRENCY = 8;
const API_CAPTIONER_STORAGE_KEY = 'AITK_CAPTION_API_SETTINGS';

type StoredCaptionApiSettings = {
  model_name_or_path?: string;
  api_base_url?: string;
  api_key?: string;
  api_protocol?: 'openai' | 'anthropic';
  api_concurrency?: number;
};

const captionApiStoragePaths: Record<keyof StoredCaptionApiSettings, string> = {
  model_name_or_path: 'config.process[0].caption.model_name_or_path',
  api_base_url: 'config.process[0].caption.api_base_url',
  api_key: 'config.process[0].caption.api_key',
  api_protocol: 'config.process[0].caption.api_protocol',
  api_concurrency: 'config.process[0].caption.api_concurrency',
};

const readStoredCaptionApiSettings = (): StoredCaptionApiSettings => {
  if (typeof window === 'undefined') {
    return {};
  }

  try {
    const raw = window.localStorage.getItem(API_CAPTIONER_STORAGE_KEY);
    if (!raw) {
      return {};
    }

    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === 'object' ? parsed : {};
  } catch {
    return {};
  }
};

const writeStoredCaptionApiSettings = (settings: StoredCaptionApiSettings) => {
  if (typeof window === 'undefined') {
    return;
  }

  window.localStorage.setItem(API_CAPTIONER_STORAGE_KEY, JSON.stringify(settings));
};

const restoreStoredCaptionApiSettings = (setJobConfig: (value: any, key?: string) => void) => {
  const stored = readStoredCaptionApiSettings();

  (Object.keys(captionApiStoragePaths) as (keyof StoredCaptionApiSettings)[]).forEach(key => {
    if (Object.prototype.hasOwnProperty.call(stored, key)) {
      setJobConfig(stored[key], captionApiStoragePaths[key]);
    }
  });
};

const CaptionSimpleJob: React.FC<Props> = ({ jobConfig, setJobConfig, gpuIDs, setGpuIDs, gpuList, showGPUSelect }) => {
  const selectedCaptionOption = captionerTypes.find(option => option.name === jobConfig.config.process[0].type);
  const additionalSections = selectedCaptionOption?.additionalSections || [];
  const defaultDraftDepth = selectedCaptionOption?.defaults?.['config.process[0].caption.mtp_depth']?.[0] ?? 3;
  const [loraModalOpen, setLoraModalOpen] = useState(false);
  const loras: CaptionLora[] = jobConfig.config.process[0].caption.loras || [];
  const setLoras = (next: CaptionLora[]) => setJobConfig(next, 'config.process[0].caption.loras');
  const addLora = (pick: LoraPick) => {
    if (loras.some(lora => lora.path === pick.path)) return;
    setLoras([...loras, { path: pick.path, name: pick.name, strength: 1.0 }]);
  };
  const [apiTestStatus, setApiTestStatus] = useState<'idle' | 'testing' | 'success' | 'error'>('idle');
  const [apiTestMessage, setApiTestMessage] = useState('');
  const isRemoteApiCaptioner = additionalSections.includes('caption.api_base_url');
  const promptTemplateValue = jobConfig.config.process[0].caption.prompt_template || defaultCaptionPromptTemplate;
  const targetLanguageValue = jobConfig.config.process[0].caption.target_lang || defaultCaptionTargetLanguage;
  const handleCaptionerChange = (value: string) => {
    handleCaptionerTypeChange(jobConfig.config.process[0].type, value, jobConfig, setJobConfig);

    const nextOption = captionerTypes.find(option => option.name === value);
    if (nextOption?.additionalSections?.includes('caption.api_base_url')) {
      restoreStoredCaptionApiSettings(setJobConfig);
    }
  };

  useEffect(() => {
    if (!additionalSections.includes('caption.caption_prompt')) {
      return;
    }

    const promptTemplate = jobConfig.config.process[0].caption.prompt_template;
    const targetLang = jobConfig.config.process[0].caption.target_lang;
    const captionPrompt = jobConfig.config.process[0].caption.caption_prompt;
    const fallbackPrompt = buildCaptionPrompt(promptTemplate, targetLang);

    if (!promptTemplate) {
      setJobConfig(defaultCaptionPromptTemplate, 'config.process[0].caption.prompt_template');
    }
    if (!targetLang) {
      setJobConfig(defaultCaptionTargetLanguage, 'config.process[0].caption.target_lang');
    }
    if (!captionPrompt) {
      setJobConfig(fallbackPrompt, 'config.process[0].caption.caption_prompt');
    }
  }, [
    additionalSections,
    jobConfig.config.process[0].caption.prompt_template,
    jobConfig.config.process[0].caption.target_lang,
    jobConfig.config.process[0].caption.caption_prompt,
    setJobConfig,
  ]);

  useEffect(() => {
    if (apiTestStatus !== 'idle') {
      setApiTestStatus('idle');
      setApiTestMessage('');
    }
  }, [
    jobConfig.config.process[0].caption.api_base_url,
    jobConfig.config.process[0].caption.api_concurrency,
    jobConfig.config.process[0].caption.api_key,
    jobConfig.config.process[0].caption.api_protocol,
    jobConfig.config.process[0].caption.model_name_or_path,
    jobConfig.config.process[0].type,
  ]);

  useEffect(() => {
    if (!additionalSections.includes('caption.api_concurrency')) {
      return;
    }

    if (!jobConfig.config.process[0].caption.api_concurrency) {
      setJobConfig(DEFAULT_API_CONCURRENCY, 'config.process[0].caption.api_concurrency');
    }
  }, [additionalSections, jobConfig.config.process[0].caption.api_concurrency, setJobConfig]);

  useEffect(() => {
    if (!isRemoteApiCaptioner) {
      return;
    }

    const captionConfig = jobConfig.config.process[0].caption;
    writeStoredCaptionApiSettings({
      model_name_or_path: captionConfig.model_name_or_path || '',
      api_base_url: captionConfig.api_base_url || '',
      api_key: captionConfig.api_key || '',
      api_protocol: captionConfig.api_protocol || 'openai',
      api_concurrency: captionConfig.api_concurrency || DEFAULT_API_CONCURRENCY,
    });
  }, [
    isRemoteApiCaptioner,
    jobConfig.config.process[0].caption.api_base_url,
    jobConfig.config.process[0].caption.api_concurrency,
    jobConfig.config.process[0].caption.api_key,
    jobConfig.config.process[0].caption.api_protocol,
    jobConfig.config.process[0].caption.model_name_or_path,
  ]);

  const applyPromptPreset = (nextTemplate: string, nextTargetLanguage: string) => {
    setJobConfig(nextTemplate, 'config.process[0].caption.prompt_template');
    setJobConfig(nextTargetLanguage, 'config.process[0].caption.target_lang');
    setJobConfig(buildCaptionPrompt(nextTemplate, nextTargetLanguage), 'config.process[0].caption.caption_prompt');
  };

  const testRemoteApi = async () => {
    const captionConfig = jobConfig.config.process[0].caption;
    if (!captionConfig.model_name_or_path?.trim()) {
      setApiTestStatus('error');
      setApiTestMessage('请先填写模型名称。');
      return;
    }
    if (!captionConfig.api_base_url?.trim()) {
      setApiTestStatus('error');
      setApiTestMessage('请先填写 Base URL。');
      return;
    }
    if (!captionConfig.api_key?.trim()) {
      setApiTestStatus('error');
      setApiTestMessage('请先填写 API Key。');
      return;
    }

    setApiTestStatus('testing');
    setApiTestMessage('正在测试 API 连通性...');

    try {
      const response = await apiClient.post('/api/caption/test-api', {
        model_name_or_path: captionConfig.model_name_or_path,
        api_base_url: captionConfig.api_base_url,
        api_key: captionConfig.api_key,
        api_protocol: captionConfig.api_protocol || 'openai',
      });
      const preview = response.data?.preview ? `，返回：${response.data.preview}` : '';
      setApiTestStatus('success');
      setApiTestMessage(`${response.data?.message || 'API 连通性测试通过'}${preview}`);
    } catch (error: any) {
      const details = error?.response?.data?.details || error?.response?.data?.error || error?.message || '未知错误';
      setApiTestStatus('error');
      setApiTestMessage(`测试失败：${details}`);
    }
  };
  const captionPrompts = selectedCaptionOption?.captionPrompts || {};
  const promptPresetNames = Object.keys(captionPrompts);
  const minNewTokens = selectedCaptionOption?.minNewTokens ?? 0;
  const newTokensOptions = maxNewTokensOptions.filter(option => parseInt(option.value) >= minNewTokens);

  return (
    <div className="text-sm text-gray-400">
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
        <div>
          <SelectInput
            label="打标器类型"
            value={jobConfig.config.process[0].type}
            onChange={handleCaptionerChange}
            options={groupedCaptionerTypes}
          />
        </div>
        {showGPUSelect && (
          <div>
            <SelectInput
              label="GPU 编号"
              value={`${gpuIDs}`}
              onChange={value => setGpuIDs(value)}
              options={gpuList.map((gpu: any) => ({ value: `${gpu.index}`, label: `GPU #${gpu.index}` }))}
            />
          </div>
        )}
      </div>
      <div className="mt-4">
        <CreatableSelectInput
          label={isRemoteApiCaptioner ? '模型名称' : '模型名称或路径'}
          value={jobConfig.config.process[0].caption.model_name_or_path || ''}
          docKey="config.process[0].caption.model_name_or_path"
          forceCustomInput={isRemoteApiCaptioner}
          onChange={(value: string | null) => {
            if (value?.trim() === '') {
              value = null;
            }
            setJobConfig(value, 'config.process[0].caption.model_name_or_path');
          }}
          placeholder=""
          options={selectedCaptionOption?.name_or_path_options || []}
          required
        />
      </div>
      {additionalSections.includes('caption.api_base_url') && (
        <div className="mt-4">
          <TextInput
            label="Base URL"
            value={jobConfig.config.process[0].caption.api_base_url || ''}
            onChange={value => setJobConfig(value, 'config.process[0].caption.api_base_url')}
            placeholder={
              (jobConfig.config.process[0].caption.api_protocol || 'openai') === 'anthropic'
                ? '例如：https://api.anthropic.com/v1'
                : '例如：https://api.openai.com/v1'
            }
            required
          />
        </div>
      )}
      {additionalSections.includes('caption.api_key') && (
        <div className="mt-4">
          <TextInput
            label="API Key"
            type="password"
            value={jobConfig.config.process[0].caption.api_key || ''}
            onChange={value => setJobConfig(value, 'config.process[0].caption.api_key')}
            placeholder="输入用于打标的 API Key"
            required
          />
        </div>
      )}
      {additionalSections.includes('caption.api_protocol') && (
        <div className="mt-4">
          <label className="block text-xs mb-1 mt-2 text-gray-300">协议标准</label>
          <div className="flex items-center gap-3">
            <span
              className={`text-sm ${
                (jobConfig.config.process[0].caption.api_protocol || 'openai') === 'openai'
                  ? 'text-white font-medium'
                  : 'text-gray-400'
              }`}
            >
              OpenAI
            </span>
            <button
              type="button"
              role="switch"
              aria-checked={(jobConfig.config.process[0].caption.api_protocol || 'openai') === 'anthropic'}
              onClick={() =>
                setJobConfig(
                  (jobConfig.config.process[0].caption.api_protocol || 'openai') === 'anthropic'
                    ? 'openai'
                    : 'anthropic',
                  'config.process[0].caption.api_protocol',
                )
              }
              className={`relative inline-flex h-6 w-11 flex-shrink-0 rounded-full border-2 border-transparent transition-colors duration-200 ease-in-out focus:outline-none focus:ring-2 focus:ring-blue-600 focus:ring-offset-2 ${
                (jobConfig.config.process[0].caption.api_protocol || 'openai') === 'anthropic'
                  ? 'bg-blue-500'
                  : 'bg-gray-600'
              }`}
            >
              <span
                className={`pointer-events-none inline-block h-5 w-5 transform rounded-full bg-white shadow ring-0 transition duration-200 ease-in-out ${
                  (jobConfig.config.process[0].caption.api_protocol || 'openai') === 'anthropic'
                    ? 'translate-x-5'
                    : 'translate-x-0'
                }`}
              />
            </button>
            <span
              className={`text-sm ${
                (jobConfig.config.process[0].caption.api_protocol || 'openai') === 'anthropic'
                  ? 'text-white font-medium'
                  : 'text-gray-400'
              }`}
            >
              Anthropic
            </span>
          </div>
        </div>
      )}
      {additionalSections.includes('caption.model_name_or_path2') && (
        <div className="mt-4">
          <CreatableSelectInput
            label="模型名称或路径 2"
            value={jobConfig.config.process[0].caption.model_name_or_path2 || ''}
            onChange={(value: string | null) => {
              if (value?.trim() === '') {
                value = null;
              }
              setJobConfig(value, 'config.process[0].caption.model_name_or_path2');
            }}
            placeholder=""
            options={selectedCaptionOption?.name_or_path2_options || []}
          />
        </div>
      )}
      {additionalSections.includes('caption.fixed_caption') && (
        <div className="mt-4">
          <TextInput
            label="固定打标文本"
            value={jobConfig.config.process[0].caption.fixed_caption || ''}
            onChange={value => {
              if (value?.trim() === '') {
                //@ts-ignore
                value = undefined;
              }
              setJobConfig(value, 'config.process[0].caption.fixed_caption');
            }}
            placeholder="如果所有音频都使用同一段文本，可在这里填写"
          />
        </div>
      )}
      {additionalSections.includes('caption.caption_format') && (
        <div className="mt-4">
          <SelectInput
            label="输出格式"
            value={jobConfig.config.process[0].caption.caption_format || 'ace_step'}
            onChange={value => setJobConfig(value, 'config.process[0].caption.caption_format')}
            options={captionFormatOptions}
          />
        </div>
      )}
      {selectedCaptionOption?.supportsLoras && (
        <div className="mt-4">
          <div className="mb-1 text-xs text-gray-300">LoRA</div>
          <div className="space-y-2">
            {loras.map((lora, index) => (
              <div key={lora.path} className="rounded-md border border-gray-800 bg-gray-950/60 px-2 py-1.5">
                <div className="flex items-center gap-2">
                  <span className="flex-1 truncate text-xs text-gray-200" title={lora.path}>{lora.name}</span>
                  <input
                    type="number"
                    step={0.05}
                    min={-2}
                    max={3}
                    value={lora.strength}
                    onChange={event => {
                      const strength = parseFloat(event.target.value);
                      const next = [...loras];
                      next[index] = { ...lora, strength: isNaN(strength) ? 0 : strength };
                      setLoras(next);
                    }}
                    className="w-16 rounded border border-gray-700 bg-gray-950 px-1.5 py-0.5 text-right text-xs text-gray-100"
                  />
                  <button
                    type="button"
                    onClick={() => setLoras(loras.filter(item => item.path !== lora.path))}
                    className="text-gray-500 hover:text-red-400"
                    title="移除"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                </div>
              </div>
            ))}
            <button
              type="button"
              onClick={() => setLoraModalOpen(true)}
              className="flex w-full items-center justify-center gap-1 rounded-md bg-gray-800 px-2 py-1 text-xs text-gray-200 hover:bg-gray-700"
            >
              <Plus className="h-3.5 w-3.5" /> 添加 LoRA
            </button>
          </div>
          <div className="mt-1 text-[11px] text-gray-500">打标时以旁路方式应用，不会合并到模型权重。</div>
          <LoraBrowserModal
            isOpen={loraModalOpen}
            onClose={() => setLoraModalOpen(false)}
            onPick={addLora}
            cloudLoras={selectedCaptionOption.cloudLoras}
          />
        </div>
      )}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-4 mt-4">
        <div>
          {selectedCaptionOption?.supportsQuantization !== false && (
            <SelectInput
              label="量化"
              value={jobConfig.config.process[0].caption.quantize ? jobConfig.config.process[0].caption.qtype : ''}
              onChange={value => {
                if (value === '') {
                  setJobConfig(false, 'config.process[0].caption.quantize');
                  value = defaultQtype;
                } else {
                  setJobConfig(true, 'config.process[0].caption.quantize');
                }
                setJobConfig(value, 'config.process[0].caption.qtype');
              }}
              options={quantizationOptions}
            />
          )}
          <div className={selectedCaptionOption?.supportsQuantization !== false ? 'mt-4' : ''}>
            <CreatableSelectInput
              label="打标文件扩展名"
              value={jobConfig.config.process[0].caption.caption_extension || 'txt'}
              onChange={value => {
                setJobConfig(value, 'config.process[0].caption.caption_extension');
              }}
              options={[
                { value: 'txt', label: 'txt' },
                { value: 'json', label: 'json' },
                { value: 'caption', label: 'caption' },
              ]}
            />
          </div>
          {additionalSections.includes('caption.max_res') && (
            <div className={selectedCaptionOption?.supportsQuantization !== false ? 'mt-4' : ''}>
              <SelectInput
                label="最大分辨率"
                value={`${jobConfig.config.process[0].caption.max_res || ''}`}
                onChange={value => {
                  const intVal = parseInt(value);
                  if (!isNaN(intVal)) {
                    setJobConfig(intVal, 'config.process[0].caption.max_res');
                  }
                }}
                options={maxResOptions}
              />
            </div>
          )}
          {additionalSections.includes('caption.max_new_tokens') && (
            <div className="mt-4">
              <SelectInput
                label="最大新 Token 数"
                value={`${jobConfig.config.process[0].caption.max_new_tokens || ''}`}
                onChange={value => {
                  const intVal = parseInt(value);
                  if (!isNaN(intVal)) {
                    setJobConfig(intVal, 'config.process[0].caption.max_new_tokens');
                  }
                }}
                options={newTokensOptions}
              />
            </div>
          )}
          {additionalSections.includes('caption.api_concurrency') && (
            <div className="mt-4">
              <NumberInput
                label="并发数"
                value={jobConfig.config.process[0].caption.api_concurrency || DEFAULT_API_CONCURRENCY}
                onChange={value => {
                  const safeValue =
                    value === null ? DEFAULT_API_CONCURRENCY : Math.max(1, Math.min(100, Math.floor(value)));
                  setJobConfig(safeValue, 'config.process[0].caption.api_concurrency');
                }}
                min={1}
                max={100}
                placeholder="默认 8"
              />
            </div>
          )}
          {additionalSections.includes('caption.prompt_template') && (
            <div className="mt-4">
              <SelectInput
                label="打标模式"
                value={promptTemplateValue}
                onChange={value => applyPromptPreset(value, targetLanguageValue)}
                options={captionPromptTemplateOptions}
              />
            </div>
          )}
          {additionalSections.includes('caption.target_lang') && (
            <div className="mt-4">
              <SelectInput
                label="打标语言"
                value={targetLanguageValue}
                onChange={value => applyPromptPreset(promptTemplateValue, value)}
                options={captionTargetLanguageOptions}
              />
            </div>
          )}
          {additionalSections.includes('caption.video_fps') && (
            <div className="mt-4">
              <SelectInput
                label="视频采样帧率"
                docKey="config.process[0].caption.video_fps"
                value={`${jobConfig.config.process[0].caption.video_fps ?? 2}`}
                onChange={value => {
                  const num = parseFloat(value);
                  if (!isNaN(num)) {
                    setJobConfig(num, 'config.process[0].caption.video_fps');
                  }
                }}
                options={videoFpsOptions}
              />
            </div>
          )}
          {additionalSections.includes('caption.batch_size') && (
            <div className="mt-4">
              <SelectInput
                label="批大小"
                value={`${jobConfig.config.process[0].caption.batch_size || ''}`}
                onChange={value => {
                  const intVal = parseInt(value);
                  if (!isNaN(intVal)) {
                    setJobConfig(intVal, 'config.process[0].caption.batch_size');
                  }
                }}
                options={batchSizeOptions}
              />
            </div>
          )}
        </div>
        <div>
          <FormGroup label="选项">
            {isRemoteApiCaptioner && (
              <div className="mb-4">
                <button
                  type="button"
                  onClick={testRemoteApi}
                  disabled={apiTestStatus === 'testing'}
                  className={`rounded-md px-3 py-2 text-sm font-medium transition-colors ${
                    apiTestStatus === 'testing'
                      ? 'bg-gray-600 text-gray-300 cursor-not-allowed'
                      : 'bg-sky-600 text-white hover:bg-sky-700'
                  }`}
                >
                  {apiTestStatus === 'testing' ? '测试中...' : '测试 API'}
                </button>
                {apiTestStatus !== 'idle' && (
                  <p
                    className={`mt-2 text-sm break-words ${
                      apiTestStatus === 'success'
                        ? 'text-green-400'
                        : apiTestStatus === 'error'
                          ? 'text-red-400'
                          : 'text-gray-300'
                    }`}
                  >
                    {apiTestMessage}
                  </p>
                )}
              </div>
            )}
            {selectedCaptionOption?.supportsLowVram !== false && (
              <Checkbox
                label="低显存"
                checked={jobConfig.config.process[0].caption.low_vram}
                onChange={value => setJobConfig(value, 'config.process[0].caption.low_vram')}
              />
            )}
            <Checkbox
              label={selectedCaptionOption?.recaptionLabel || '重新打标'}
              docKey={selectedCaptionOption?.recaptionLabel ? 'config.process[0].caption.ground_again' : undefined}
              checked={jobConfig.config.process[0].caption.recaption}
              onChange={value => setJobConfig(value, 'config.process[0].caption.recaption')}
            />
            {!selectedCaptionOption?.noCompile && (
              <Checkbox
                label="编译模型"
                checked={jobConfig.config.process[0].caption.compile || false}
                onChange={value => setJobConfig(value, 'config.process[0].caption.compile')}
              />
            )}
            {additionalSections.includes('caption.extract_vocals_before_transcribe') && (
              <Checkbox
                label="转录前提取人声"
                checked={jobConfig.config.process[0].caption.extract_vocals_before_transcribe || false}
                onChange={value => setJobConfig(value, 'config.process[0].caption.extract_vocals_before_transcribe')}
              />
            )}
            {additionalSections.includes('caption.keep_timestamps') && (
              <Checkbox
                label="保留歌词时间戳"
                checked={jobConfig.config.process[0].caption.keep_timestamps || false}
                onChange={value => setJobConfig(value, 'config.process[0].caption.keep_timestamps')}
              />
            )}
            {additionalSections.includes('caption.thinking') && (
              <Checkbox
                label="思考模式"
                checked={jobConfig.config.process[0].caption.thinking || false}
                onChange={value => setJobConfig(value, 'config.process[0].caption.thinking')}
              />
            )}
            {additionalSections.includes('caption.caption_grounding') && (
              <>
                <Checkbox
                  label="Caption Grounding"
                  docKey="config.process[0].caption.caption_grounding"
                  checked={jobConfig.config.process[0].caption.caption_grounding || false}
                  onChange={value => setJobConfig(value, 'config.process[0].caption.caption_grounding')}
                />
                {jobConfig.config.process[0].caption.caption_grounding && (
                  <Checkbox
                    label="Use Existing Caption"
                    docKey="config.process[0].caption.use_existing_caption"
                    checked={jobConfig.config.process[0].caption.use_existing_caption || false}
                    onChange={value => setJobConfig(value, 'config.process[0].caption.use_existing_caption')}
                  />
                )}
              </>
            )}
            {additionalSections.includes('caption.mtp') && (
              <>
                <Checkbox
                  label="MTP 推测解码"
                  docKey="config.process[0].caption.mtp"
                  checked={jobConfig.config.process[0].caption.mtp ?? true}
                  onChange={value => setJobConfig(value, 'config.process[0].caption.mtp')}
                />
                {(jobConfig.config.process[0].caption.mtp ?? true) && (
                  <div className="pt-2">
                    <SelectInput
                      label="MTP 草稿深度"
                      docKey="config.process[0].caption.mtp_depth"
                      value={`${jobConfig.config.process[0].caption.mtp_depth ?? defaultDraftDepth}`}
                      onChange={value => {
                        const intVal = parseInt(value);
                        if (!isNaN(intVal)) {
                          setJobConfig(intVal, 'config.process[0].caption.mtp_depth');
                        }
                      }}
                      options={(selectedCaptionOption?.mtpDepthOptions ?? mtpDepthOptions).map(option =>
                        option.value === String(defaultDraftDepth) ? { ...option, label: `${option.label}（默认）` } : option,
                      )}
                    />
                  </div>
                )}
              </>
            )}
            {additionalSections.includes('caption.cuda_graph') && (
              <Checkbox
                label="CUDA 图解码"
                docKey="config.process[0].caption.cuda_graph"
                checked={jobConfig.config.process[0].caption.cuda_graph ?? true}
                onChange={value => setJobConfig(value, 'config.process[0].caption.cuda_graph')}
              />
            )}
            {additionalSections.includes('caption.vision_bf16') && (
              <Checkbox
                label="视觉编码器使用 bf16"
                docKey="config.process[0].caption.vision_bf16"
                checked={jobConfig.config.process[0].caption.vision_bf16 ?? true}
                onChange={value => setJobConfig(value, 'config.process[0].caption.vision_bf16')}
              />
            )}
            {additionalSections.includes('caption.layer_offloading') && (
              <>
                <Checkbox
                  label="层级卸载"
                  checked={jobConfig.config.process[0].caption.layer_offloading || false}
                  onChange={value => setJobConfig(value, 'config.process[0].caption.layer_offloading')}
                />
                {jobConfig.config.process[0].caption.layer_offloading && (
                  <div className="pt-2">
                    <SliderInput
                      label="卸载比例"
                      value={Math.round((jobConfig.config.process[0].caption.layer_offloading_percent ?? 1) * 100)}
                      onChange={value =>
                        setJobConfig(value * 0.01, 'config.process[0].caption.layer_offloading_percent')
                      }
                      min={0}
                      max={100}
                      step={1}
                    />
                  </div>
                )}
              </>
            )}
          </FormGroup>
        </div>
      </div>
      {additionalSections.includes('caption.caption_prompt') && (
        <div className="mt-4">
          {promptPresetNames.length > 1 && (
            <div className="mb-4">
              <SelectInput
                label="提示词预设"
                value={
                  promptPresetNames.find(
                    name => captionPrompts[name] === jobConfig.config.process[0].caption.caption_prompt,
                  ) || ''
                }
                onChange={value => {
                  if (captionPrompts[value] !== undefined) {
                    setJobConfig(captionPrompts[value], 'config.process[0].caption.caption_prompt');
                  }
                }}
                options={[
                  { value: '', label: '- 自定义 -' },
                  ...promptPresetNames.map(name => ({ value: name, label: name })),
                ]}
              />
            </div>
          )}
          {additionalSections.includes('caption.system_prompt') && (
            <div className="mb-4">
              <TextInput
                label="系统提示词"
                docKey="config.process[0].caption.system_prompt"
                value={jobConfig.config.process[0].caption.system_prompt || ''}
                onChange={value => {
                  setJobConfig(value?.trim() === '' ? undefined : value, 'config.process[0].caption.system_prompt');
                }}
                placeholder="可选的系统提示词"
              />
            </div>
          )}
          <TextAreaInput
            label="打标提示词"
            docKey="config.process[0].caption.caption_prompt"
            value={jobConfig.config.process[0].caption.caption_prompt || ''}
            onChange={value => {
              setJobConfig(value, 'config.process[0].caption.caption_prompt');
            }}
            placeholder="输入打标提示词"
          />
        </div>
      )}
    </div>
  );
};

export default CaptionSimpleJob;
