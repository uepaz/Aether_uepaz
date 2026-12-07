import { runInNewContext } from 'node:vm'
import { describe, expect, it } from 'vitest'

import {
  base64UrlEncodeUtf8,
  buildCcSwitchProviderImportUrl,
  type CcSwitchTargetApp,
} from '@/features/api-keys/utils/ccswitchImport'

function decodeBase64Url(value: string): string {
  const padded = `${value}${'='.repeat((4 - (value.length % 4)) % 4)}`
    .replace(/-/g, '+')
    .replace(/_/g, '/')
  const binary = atob(padded)
  const bytes = Uint8Array.from(binary, char => char.charCodeAt(0))
  return new TextDecoder().decode(bytes)
}

function parseImportUrl(url: string) {
  const parsed = new URL(url)
  const params = parsed.searchParams
  const config = params.get('config')
  if (!config) throw new Error('missing config')
  return {
    parsed,
    params,
    config: JSON.parse(decodeBase64Url(config)) as Record<string, unknown>,
  }
}

function parseUsageScript(params: URLSearchParams) {
  const usageScript = params.get('usageScript')
  if (!usageScript) throw new Error('missing usage script')
  return runInNewContext(decodeBase64Url(usageScript)) as {
    extractor: (response: { plan_name?: string }) => { planName: string }
  }
}

const baseInput = {
  baseUrl: 'https://aether.example.com',
  apiKey: 'sk-user-live-1',
  apiKeyName: 'primary',
  siteName: 'UpToken',
  modelId: 'gpt-5',
}

describe('ccswitchImport', () => {
  it('encodes UTF-8 text as base64url without padding', () => {
    const encoded = base64UrlEncodeUtf8('Aether 中文+/=')

    expect(encoded).not.toContain('+')
    expect(encoded).not.toContain('/')
    expect(encoded).not.toContain('=')
    expect(new TextDecoder().decode(Uint8Array.from(atob(`${encoded}${'='.repeat((4 - (encoded.length % 4)) % 4)}`.replace(/-/g, '+').replace(/_/g, '/')), char => char.charCodeAt(0)))).toBe('Aether 中文+/=')
  })

  it('builds a Claude Code import URL with separate Claude model env fields', () => {
    const { params, config } = parseImportUrl(buildCcSwitchProviderImportUrl({
      ...baseInput,
      targetApp: 'claude',
      modelIds: {
        haiku: 'gpt-5.4-mini',
        sonnet: 'gpt-5',
        opus: 'gpt-5.1-pro',
      },
    }))

    expect(params.get('resource')).toBe('provider')
    expect(params.get('app')).toBe('claude')
    expect(params.get('name')).toBe('UpToken')
    expect(params.get('icon')).toBe('claude')
    expect(params.get('enabled')).toBe('true')
    expect(params.get('configFormat')).toBe('json')
    expect(params.get('usageEnabled')).toBe('true')
    expect(params.get('usageBaseUrl')).toBe('https://aether.example.com')
    expect(params.get('usageApiKey')).toBe('sk-user-live-1')
    expect(params.get('usageAutoInterval')).toBe('30')
    expect(params.get('endpoint')).toBe('https://aether.example.com')
    expect(params.get('apiKey')).toBe('sk-user-live-1')
    expect(params.get('model')).toBe('gpt-5')
    expect(params.get('haikuModel')).toBe('gpt-5.4-mini')
    expect(params.get('sonnetModel')).toBe('gpt-5')
    expect(params.get('opusModel')).toBe('gpt-5.1-pro')
    const usageScript = params.get('usageScript') || ''
    expect(usageScript).not.toBe('')
    expect(usageScript).not.toContain('(')
    expect(usageScript).not.toContain('+')
    expect(usageScript).not.toContain('/')
    const decodedUsageScript = decodeBase64Url(usageScript)
    expect(decodedUsageScript).toContain('/api/ccswitch/usage')
    expect(decodedUsageScript).toContain('Authorization')
    const { extractor } = parseUsageScript(params)
    expect(extractor({}).planName).toBe('UpToken')
    expect(extractor({ plan_name: 'UpToken Unlimited' }).planName).toBe('UpToken Unlimited')
    expect(config).toEqual({
      env: {
        ANTHROPIC_AUTH_TOKEN: 'sk-user-live-1',
        ANTHROPIC_BASE_URL: 'https://aether.example.com',
        ANTHROPIC_MODEL: 'gpt-5',
        ANTHROPIC_DEFAULT_HAIKU_MODEL: 'gpt-5.4-mini',
        ANTHROPIC_DEFAULT_SONNET_MODEL: 'gpt-5',
        ANTHROPIC_DEFAULT_OPUS_MODEL: 'gpt-5.1-pro',
      },
    })
  })

  it('uses the site name in the Codex import URL and TOML config', () => {
    const { params, config } = parseImportUrl(buildCcSwitchProviderImportUrl({
      ...baseInput,
      targetApp: 'codex',
      providerName: '  ',
    }))

    expect(params.get('app')).toBe('codex')
    expect(params.get('name')).toBe('UpToken')
    expect(params.get('icon')).toBe('openai')
    expect(params.get('endpoint')).toBe('https://aether.example.com/v1')
    expect(params.get('apiKey')).toBe('sk-user-live-1')
    expect(params.get('model')).toBe('gpt-5')
    expect(config.auth).toEqual({ OPENAI_API_KEY: 'sk-user-live-1' })
    expect(config.config).toContain('model_provider = "uptoken"')
    expect(config.config).toContain('model = "gpt-5"')
    expect(config.config).toContain([
      '[model_providers.uptoken]',
      'name = "UpToken"',
      'base_url = "https://aether.example.com/v1"',
      'model_catalog_url = "https://aether.example.com/codex/models"',
    ].join('\n'))
    expect(config.config).toContain('wire_api = "responses"')
  })

  it('uses the site name in the import, Codex config and usage fallback when a custom name is entered', () => {
    const siteName = 'UpToken "团队" \\ 本地\nCodex {{baseUrl}}'
    const { params, config } = parseImportUrl(buildCcSwitchProviderImportUrl({
      ...baseInput,
      targetApp: 'codex',
      siteName,
      providerName: '手填的名称',
    }))

    expect(params.get('name')).toBe(siteName)
    expect(config.config).toContain('name = "UpToken \\"团队\\" \\\\ 本地\\nCodex {{baseUrl}}"')
    const usageScript = decodeBase64Url(params.get('usageScript') || '')
    expect(usageScript.match(/\{\{baseUrl\}\}/g)).toHaveLength(1)
    const { extractor } = parseUsageScript(params)
    expect(extractor({}).planName).toBe(siteName)
    expect(extractor({ plan_name: 'UpToken Unlimited' }).planName).toBe('UpToken Unlimited')
  })

  it.each([
    ['gemini', {
      GEMINI_API_KEY: 'sk-user-live-1',
      GOOGLE_GEMINI_BASE_URL: 'https://aether.example.com',
      GEMINI_MODEL: 'gpt-5',
    }],
    ['opencode', {
      npm: '@ai-sdk/openai-compatible',
      options: {
        baseURL: 'https://aether.example.com/v1',
        apiKey: 'sk-user-live-1',
      },
      models: {
        'gpt-5': { name: 'gpt-5' },
      },
    }],
    ['openclaw', {
      baseUrl: 'https://aether.example.com/v1',
      apiKey: 'sk-user-live-1',
      api: 'openai-completions',
      models: [{ id: 'gpt-5', name: 'gpt-5' }],
    }],
    ['hermes', {
      name: 'UpToken',
      base_url: 'https://aether.example.com/v1',
      api_key: 'sk-user-live-1',
      api_mode: 'chat_completions',
      models: [{ id: 'gpt-5', name: 'gpt-5' }],
    }],
  ] satisfies Array<[CcSwitchTargetApp, Record<string, unknown>]>)('builds %s import config', (targetApp, expectedConfig) => {
    const { params, config } = parseImportUrl(buildCcSwitchProviderImportUrl({
      ...baseInput,
      targetApp,
      providerName: '手填的名称',
    }))

    expect(params.get('app')).toBe(targetApp)
    expect(params.get('name')).toBe('UpToken')
    expect(params.get('endpoint')).toBe(
      targetApp === 'gemini'
        ? 'https://aether.example.com'
        : 'https://aether.example.com/v1',
    )
    expect(params.get('apiKey')).toBe('sk-user-live-1')
    expect(params.get('model')).toBe('gpt-5')
    expect(config).toEqual(expectedConfig)
  })
})
