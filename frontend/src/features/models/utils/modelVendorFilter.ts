import type { GlobalModelResponse } from '@/api/global-models'

export const ALL_MODEL_VENDOR_ID = '__all__'
export const OTHER_MODEL_VENDOR_ID = '__other__'

export interface ModelVendorDescriptor {
  id: string
  name: string
  logoId: string | null
  priority: number
}

export interface ModelVendorGroup extends ModelVendorDescriptor {
  count: number
}

interface CanonicalVendorRule extends ModelVendorDescriptor {
  pattern: RegExp
  providerIds?: string[]
}

const CANONICAL_VENDOR_RULES: CanonicalVendorRule[] = [
  {
    id: 'anthropic',
    name: 'Anthropic',
    logoId: 'anthropic',
    priority: 0,
    pattern: /(?:^|[\s/_.-])claude(?:$|[\s/_.-]|\d)/i,
    providerIds: ['anthropic'],
  },
  {
    id: 'openai',
    name: 'OpenAI',
    logoId: 'openai',
    priority: 1,
    pattern: /(?:^|[\s/_.-])(gpt|chatgpt|codex|dall-e|sora|whisper|tts|omni-moderation|text-embedding|o[134])(?:$|[\s/_.-]|\d)/i,
    providerIds: ['openai'],
  },
  {
    id: 'google',
    name: 'Google',
    logoId: 'google',
    priority: 2,
    pattern: /(?:^|[\s/_.-])(gemini|gemma|imagen|veo|palm)(?:$|[\s/_.-]|\d)/i,
    providerIds: ['google'],
  },
  {
    id: 'deepseek',
    name: 'DeepSeek',
    logoId: 'deepseek',
    priority: 3,
    pattern: /deepseek/i,
    providerIds: ['deepseek'],
  },
  {
    id: 'xai',
    name: 'xAI',
    logoId: 'xai',
    priority: 4,
    pattern: /(?:^|[\s/_.-])grok(?:$|[\s/_.-]|\d)/i,
    providerIds: ['xai'],
  },
  {
    id: 'alibaba',
    name: 'Alibaba',
    logoId: 'alibaba',
    priority: 5,
    pattern: /(?:^|[\s/_.-])(qwen|qwq|qvq|wanx|wan2)(?:$|[\s/_.-]|\d)/i,
    providerIds: ['alibaba', 'alibaba-cn', 'dashscope'],
  },
  {
    id: 'zhipuai',
    name: 'Zhipu',
    logoId: 'zhipuai',
    priority: 6,
    pattern: /(?:^|[\s/_.-])(glm|chatglm|cogview|cogvideo)(?:$|[\s/_.-]|\d)/i,
    providerIds: ['zhipuai', 'zhipu'],
  },
  {
    id: 'moonshotai',
    name: 'Moonshot',
    logoId: 'moonshotai',
    priority: 7,
    pattern: /kimi|moonshot/i,
    providerIds: ['moonshotai', 'moonshotai-cn'],
  },
  {
    id: 'minimax',
    name: 'MiniMax',
    logoId: 'minimax',
    priority: 8,
    pattern: /minimax|abab/i,
    providerIds: ['minimax', 'minimax-cn'],
  },
  {
    id: 'mistral',
    name: 'Mistral',
    logoId: 'mistral',
    priority: 9,
    pattern: /mistral|mixtral|codestral|pixtral|ministral|devstral|magistral/i,
    providerIds: ['mistral'],
  },
  {
    id: 'llama',
    name: 'Meta',
    logoId: 'llama',
    priority: 10,
    pattern: /(?:^|[\s/_.-])llama(?:$|[\s/_.-]|\d)/i,
    providerIds: ['llama', 'meta'],
  },
  {
    id: 'cohere',
    name: 'Cohere',
    logoId: 'cohere',
    priority: 11,
    pattern: /(?:^|[\s/_.-])(command|rerank|cohere)(?:$|[\s/_.-]|\d)/i,
    providerIds: ['cohere'],
  },
  {
    id: 'perplexity',
    name: 'Perplexity',
    logoId: 'perplexity',
    priority: 12,
    pattern: /(?:^|[\s/_.-])(sonar|pplx|perplexity)(?:$|[\s/_.-]|\d)/i,
    providerIds: ['perplexity'],
  },
  {
    id: 'stepfun',
    name: 'StepFun',
    logoId: 'stepfun',
    priority: 13,
    pattern: /(?:^|[\s/_.-])step(?:[-_.]?\d)/i,
    providerIds: ['stepfun'],
  },
  {
    id: 'volcengine',
    name: 'Doubao',
    logoId: 'volcengine',
    priority: 14,
    pattern: /doubao|seedance|seedream|skylark/i,
    providerIds: ['volcengine', 'bytedance'],
  },
]

const AGGREGATOR_PROVIDER_IDS = new Set([
  'openrouter',
  'siliconflow',
  'togetherai',
  'fireworks-ai',
  'amazon-bedrock',
  'bedrock',
  'google-vertex',
  'google-vertex-anthropic',
  'azure',
  'cloudflare-workers-ai',
  'github-models',
  'vercel',
  'groq',
  'cerebras',
  'deepinfra',
  'novita-ai',
  'nebius',
  'chutes',
])

type ModelVendorInput = Pick<GlobalModelResponse, 'name' | 'display_name' | 'config'>

export function resolveModelVendor(model: ModelVendorInput): ModelVendorDescriptor {
  const searchable = `${model.name || ''} ${model.display_name || ''}`.trim()
  for (const rule of CANONICAL_VENDOR_RULES) {
    if (rule.pattern.test(searchable)) {
      return {
        id: rule.id,
        name: rule.name,
        logoId: rule.logoId,
        priority: rule.priority,
      }
    }
  }

  const pricingSource = model.config?.pricing_source as {
    provider_id?: string | null
    provider_name?: string | null
  } | undefined
  const rawProviderId = typeof pricingSource?.provider_id === 'string'
    ? pricingSource.provider_id.trim().toLowerCase()
    : ''

  if (rawProviderId) {
    const matchedByProvider = CANONICAL_VENDOR_RULES.find(rule =>
      rule.providerIds?.includes(rawProviderId),
    )
    if (matchedByProvider) {
      return {
        id: matchedByProvider.id,
        name: matchedByProvider.name,
        logoId: matchedByProvider.logoId,
        priority: matchedByProvider.priority,
      }
    }
    if (!AGGREGATOR_PROVIDER_IDS.has(rawProviderId)) {
      const displayName = typeof pricingSource?.provider_name === 'string' && pricingSource.provider_name.trim()
        ? pricingSource.provider_name.trim()
        : rawProviderId
      return {
        id: rawProviderId,
        name: displayName,
        logoId: rawProviderId,
        priority: 100,
      }
    }
  }

  return {
    id: OTHER_MODEL_VENDOR_ID,
    name: OTHER_MODEL_VENDOR_ID,
    logoId: null,
    priority: 999,
  }
}

export function buildModelVendorGroups(models: ModelVendorInput[]): ModelVendorGroup[] {
  const map = new Map<string, ModelVendorGroup>()
  for (const model of models) {
    const vendor = resolveModelVendor(model)
    const existing = map.get(vendor.id)
    if (existing) {
      existing.count += 1
    } else {
      map.set(vendor.id, { ...vendor, count: 1 })
    }
  }
  return Array.from(map.values()).sort((a, b) => {
    if (a.priority !== b.priority) return a.priority - b.priority
    if (b.count !== a.count) return b.count - a.count
    return a.name.localeCompare(b.name)
  })
}
