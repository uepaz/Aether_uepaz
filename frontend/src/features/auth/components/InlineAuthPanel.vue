<template>
  <div class="inline-auth-panel">
    <!-- Already Authenticated State -->
    <div
      v-if="authStore.isAuthenticated"
      class="form-pane auth-signed-in"
    >
      <div class="session-eyebrow">
        <span class="session-dot" />
        <span>{{ signedInEyebrow }}</span>
      </div>

      <div class="editorial-switch signed-in-heading">
        <span class="editorial-tab active cursor-default">
          {{ welcomeBackTitle }}
        </span>
      </div>

      <!-- Compact frosted identity strip (matches input surface craft) -->
      <div class="identity-strip">
        <div
          class="identity-avatar"
          aria-hidden="true"
        >
          {{ userInitial }}
        </div>
        <div class="identity-meta">
          <div class="identity-name">
            {{ userDisplayName }}
          </div>
          <div
            v-if="userSubline"
            class="identity-sub"
          >
            {{ userSubline }}
          </div>
        </div>
        <span class="identity-role">
          {{ userRoleLabel }}
        </span>
      </div>

      <!-- Primary CTA -->
      <RouterLink
        :to="dashboardPath"
        class="primary-btn dashboard-cta no-underline"
      >
        <span>{{ t('site.home.enterDashboard') }}</span>
        <ArrowRight class="cta-arrow h-4 w-4" />
      </RouterLink>

      <!-- Quick navigation shortcuts -->
      <div class="quick-links-grid">
        <RouterLink
          :to="quickLinks.keysPath"
          class="quick-link-btn no-underline"
        >
          <KeyRound class="h-3.5 w-3.5 shrink-0" />
          <span class="truncate">{{ t('nav.apiKeys') }}</span>
        </RouterLink>
        <RouterLink
          :to="quickLinks.usagePath"
          class="quick-link-btn no-underline"
        >
          <BarChart3 class="h-3.5 w-3.5 shrink-0" />
          <span class="truncate">{{ t('nav.usageStats') }}</span>
        </RouterLink>
      </div>

      <!-- Footer matching guest auth-footer rhythm -->
      <div class="auth-footer">
        <nav
          class="footer-nav-links"
          aria-label="Quick user shortcuts"
        >
          <RouterLink
            to="/dashboard"
            class="footer-muted-link no-underline"
          >
            {{ t('nav.dashboard') }}
          </RouterLink>
          <RouterLink
            to="/dashboard/models"
            class="footer-muted-link no-underline"
          >
            {{ t('nav.modelCatalog') }}
          </RouterLink>
          <RouterLink
            to="/dashboard/wallet"
            class="footer-muted-link no-underline"
          >
            {{ walletShortLabel }}
          </RouterLink>
        </nav>
        <button
          type="button"
          class="logout-action"
          :disabled="loggingOut"
          @click="handleLogout"
        >
          <LogOut class="h-3.5 w-3.5" />
          <span>{{ t('common.logout') }}</span>
        </button>
      </div>
    </div>

    <!-- Guest Login / Register Flow -->
    <template v-else>
      <!-- Editorial Serif Heading Switcher -->
      <div
        class="editorial-switch"
        role="tablist"
      >
        <button
          type="button"
          class="editorial-tab"
          :class="{ active: activeMode === 'login' }"
          role="tab"
          :aria-selected="activeMode === 'login'"
          @click="switchMode('login')"
        >
          {{ t('auth.login.submit') }}
        </button>
        <button
          v-if="allowRegistration"
          type="button"
          class="editorial-tab"
          :class="{ active: activeMode === 'register' }"
          role="tab"
          :aria-selected="activeMode === 'register'"
          @click="switchMode('register')"
        >
          {{ t('auth.register.submit') }}
        </button>
      </div>

      <!-- LOGIN PANE -->
      <form
        v-if="activeMode === 'login'"
        ref="loginFormEl"
        name="login"
        action="/api/auth/login"
        method="post"
        class="form-pane"
        autocomplete="on"
        data-form-type="login"
        :data-oauth-count="oauthProviders.length"
        @submit.prevent="handleLogin"
      >
        <p class="auth-desc">
          {{ t('auth.login.title', { siteName: siteName || 'UpToken' }) }}
        </p>

        <!-- Demo Mode Quick Fill -->
        <div
          v-if="isDemo"
          class="demo-box"
        >
          <p class="demo-title">
            {{ t('auth.login.demoMode') }}
          </p>
          <div class="demo-list">
            <button
              type="button"
              class="demo-item"
              @click="fillDemoAccount('admin')"
            >
              <span class="demo-badge demo-badge-primary">A</span>
              <span>admin@demo.aether.io / demo123</span>
            </button>
            <button
              type="button"
              class="demo-item"
              @click="fillDemoAccount('user')"
            >
              <span class="demo-badge">U</span>
              <span>user@demo.aether.io / demo123</span>
            </button>
          </div>
        </div>

        <!-- Adaptive OAuth Providers (0 / 1 / 2 / 3+) -->
        <div
          v-if="oauthProviders.length > 0"
          class="oauth-section"
        >
          <div
            class="oauth-grid"
            :data-cols="Math.min(oauthProviders.length, 3)"
          >
            <button
              v-for="p in oauthProviders"
              :key="p.provider_type"
              type="button"
              class="oauth-btn"
              :title="p.display_name"
              @click="handleOAuthLogin(p.provider_type)"
            >
              <!-- eslint-disable vue/no-v-html -->
              <span
                class="oauth-icon"
                v-html="getOAuthIcon(p.provider_type, p.icon_url)"
              />
              <!-- eslint-enable vue/no-v-html -->
              <span class="truncate">
                {{ oauthProviders.length === 1
                  ? t('auth.login.oauthWithProvider', { provider: p.display_name })
                  : p.display_name }}
              </span>
            </button>
          </div>
          <div class="divider-row">
            {{ t('auth.login.accountPassword') }}
          </div>
        </div>

        <!-- Local / LDAP Auth Tabs -->
        <div
          v-if="showAuthTypeTabs"
          class="sub-auth-tabs"
        >
          <button
            type="button"
            class="sub-auth-tab"
            :class="{ active: authType === 'local' }"
            @click="authType = 'local'"
          >
            {{ t('auth.login.local') }}
          </button>
          <button
            type="button"
            class="sub-auth-tab"
            :class="{ active: authType === 'ldap' }"
            @click="authType = 'ldap'"
          >
            {{ t('auth.login.ldap') }}
          </button>
        </div>

        <div class="field">
          <div class="field-head">
            <label for="home-login-username">{{ t('auth.login.usernameEmail') }}</label>
            <button
              v-if="ldapExclusive && authType === 'ldap'"
              type="button"
              class="muted-action"
              @click="authType = 'local'"
            >
              {{ t('auth.login.adminLocal') }}
            </button>
            <button
              v-if="ldapExclusive && authType === 'local'"
              type="button"
              class="muted-action"
              @click="authType = 'ldap'"
            >
              {{ t('auth.login.backToLdap') }}
            </button>
          </div>
          <input
            id="home-login-username"
            v-model="loginForm.email"
            type="text"
            name="username"
            required
            :placeholder="t('auth.login.usernamePlaceholder')"
            autocomplete="username"
            autocapitalize="none"
            spellcheck="false"
            class="editorial-input"
          >
        </div>

        <div class="field">
          <div class="field-head">
            <label for="home-login-password">{{ t('auth.login.password') }}</label>
          </div>
          <input
            id="home-login-password"
            v-model="loginForm.password"
            type="password"
            name="password"
            required
            :placeholder="t('auth.login.passwordPlaceholder')"
            autocomplete="current-password"
            class="editorial-input"
          >
        </div>

        <button
          type="submit"
          class="primary-btn"
          :disabled="authStore.loading"
        >
          {{ authStore.loading ? t('auth.login.submitting') : t('auth.login.submit') }}
        </button>

        <div
          v-if="allowRegistration"
          class="auth-footer"
        >
          <span>{{ t('auth.login.noAccount') }}</span>
          <button
            type="button"
            class="text-action"
            @click="switchMode('register')"
          >
            {{ t('auth.login.registerNow') }}
          </button>
        </div>
        <p
          v-else-if="!isDemo"
          class="contact-admin-hint"
        >
          {{ t('auth.login.contactAdmin') }}
        </p>
      </form>

      <!-- REGISTER PANE -->
      <form
        v-else
        class="form-pane register-pane"
        autocomplete="off"
        data-form-type="other"
        @submit.prevent="handleRegisterSubmit"
      >
        <p class="auth-desc">
          {{ emailConfigured ? t('auth.register.fillEmailInfo') : t('auth.register.fillBasicInfo') }}
        </p>

        <!-- Email (only when email service is configured) -->
        <div
          v-if="emailConfigured"
          class="field"
        >
          <div class="field-head">
            <label for="home-reg-email">
              {{ t('auth.register.email') }}
              <span
                v-if="requireEmailVerification"
                class="required-mark"
              >*</span>
            </label>
            <span
              v-if="!requireEmailVerification"
              class="field-hint-tag"
            >{{ t('auth.register.optional') }}</span>
          </div>
          <div class="input-row">
            <input
              id="home-reg-email"
              v-model="regForm.email"
              type="email"
              placeholder="hello@example.com"
              :required="requireEmailVerification"
              :disabled="regLoading || emailVerified"
              autocomplete="off"
              class="editorial-input"
            >
            <button
              v-if="requireEmailVerification"
              type="button"
              class="send-code-btn"
              :disabled="isSendingCode || !canSendCode || emailVerified"
              @click="handleSendCode"
            >
              {{ sendCodeButtonText }}
            </button>
          </div>
        </div>

        <!-- Turnstile -->
        <div
          v-if="turnstileRequired"
          class="field"
        >
          <div class="field-head">
            <label>{{ t('auth.register.turnstile') }} <span class="required-mark">*</span></label>
          </div>
          <TurnstileWidget
            ref="turnstileWidgetRef"
            v-model="turnstileToken"
            :site-key="turnstileSiteKey"
            :action="currentTurnstileAction"
            :disabled="regLoading || isSendingCode"
            @error="handleTurnstileError"
          />
        </div>

        <!-- 6-Digit Email Verification Code -->
        <div
          v-if="emailConfigured && requireEmailVerification"
          class="field"
        >
          <div class="field-head">
            <label>{{ t('auth.register.verificationCode') }} <span class="required-mark">*</span></label>
            <span
              v-if="emailVerified"
              class="verified-tag"
            >{{ t('auth.register.verified') }}</span>
          </div>
          <div class="code-digits-row">
            <input
              v-for="(_, index) in 6"
              :key="index"
              :ref="(el) => setCodeInputRef(index, el as HTMLInputElement)"
              v-model="codeDigits[index]"
              type="text"
              inputmode="numeric"
              maxlength="1"
              autocomplete="off"
              data-form-type="other"
              class="code-digit-input"
              :class="{ 'is-error': verificationError }"
              :disabled="emailVerified || isSendingCode"
              @input="handleCodeInput(index, $event)"
              @keydown="handleCodeKeyDown(index, $event)"
              @paste="handleCodePaste"
            >
          </div>
        </div>

        <!-- Username -->
        <div class="field">
          <div class="field-head">
            <label for="home-reg-username">
              {{ t('auth.register.username') }} <span class="required-mark">*</span>
            </label>
          </div>
          <input
            id="home-reg-username"
            v-model="regForm.username"
            type="text"
            :placeholder="t('auth.register.usernamePlaceholder')"
            required
            autocomplete="off"
            :disabled="regLoading"
            class="editorial-input"
            :class="{ 'is-error': !!usernameError }"
          >
          <p
            v-if="usernameError"
            class="field-error"
          >
            {{ usernameError }}
          </p>
        </div>

        <!-- Password -->
        <div class="field">
          <div class="field-head">
            <label :for="`home-reg-pwd-${formNonce}`">
              {{ t('auth.register.password') }} <span class="required-mark">*</span>
            </label>
          </div>
          <input
            :id="`home-reg-pwd-${formNonce}`"
            v-model="regForm.password"
            type="password"
            autocomplete="new-password"
            :name="`pwd-${formNonce}`"
            :placeholder="getPasswordPolicyPlaceholder(passwordPolicyLevel)"
            required
            :disabled="regLoading"
            class="editorial-input"
            :class="{ 'is-error': !!passwordError }"
          >
          <p
            v-if="passwordError"
            class="field-error"
          >
            {{ passwordError }}
          </p>
          <p
            v-else
            class="field-hint"
          >
            {{ passwordHint }}
          </p>
        </div>

        <!-- Confirm Password -->
        <div class="field">
          <div class="field-head">
            <label :for="`home-reg-pwd2-${formNonce}`">
              {{ t('auth.register.confirmPassword') }} <span class="required-mark">*</span>
            </label>
          </div>
          <input
            :id="`home-reg-pwd2-${formNonce}`"
            v-model="regForm.confirmPassword"
            type="password"
            autocomplete="new-password"
            :name="`pwd-confirm-${formNonce}`"
            :placeholder="t('auth.register.confirmPasswordPlaceholder')"
            required
            :disabled="regLoading"
            class="editorial-input"
            :class="{ 'is-error': !!(regForm.confirmPassword && regForm.password !== regForm.confirmPassword) }"
          >
          <p
            v-if="regForm.confirmPassword && regForm.password !== regForm.confirmPassword"
            class="field-error"
          >
            {{ t('auth.register.passwordMismatch') }}
          </p>
        </div>

        <!-- Invite Code -->
        <div class="field">
          <div class="field-head">
            <label for="home-reg-invite">{{ t('auth.register.inviteCodeLabel') }}</label>
            <span class="field-hint-tag">{{ t('auth.register.optional') }}</span>
          </div>
          <input
            id="home-reg-invite"
            :value="inviteCode"
            type="text"
            :placeholder="t('auth.register.inviteCodePlaceholder')"
            :disabled="regLoading"
            autocomplete="off"
            class="editorial-input"
            :class="{ 'is-error': !!inviteCodeError }"
            @input="updateInviteCode(($event.target as HTMLInputElement).value)"
            @blur="!regLoading && validateInviteCode()"
          >
          <p
            v-if="inviteCodeError"
            class="field-error"
            role="alert"
          >
            {{ inviteCodeError }}
          </p>
        </div>

        <!-- Privacy Policy -->
        <div
          v-if="privacyPolicyEnabled"
          class="privacy-box"
        >
          <label class="privacy-label">
            <Checkbox
              :checked="privacyAccepted"
              class="mt-0.5 shrink-0"
              @update:checked="privacyAccepted = !!$event"
            />
            <span class="leading-5">
              {{ t('auth.register.privacyPrefix') }}
              <button
                type="button"
                class="text-action"
                @click="privacyDialogOpen = true"
              >
                {{ t('site.privacy.title') }}
              </button>
              <RouterLink
                to="/privacy-policy"
                target="_blank"
                class="privacy-ext-link"
              >
                {{ t('auth.register.openInNewWindow') }}
              </RouterLink>
            </span>
          </label>
        </div>

        <button
          type="submit"
          class="primary-btn"
          :disabled="regLoading || !canSubmitRegister"
        >
          {{ regLoading ? regLoadingText : t('auth.register.submit') }}
        </button>

        <div class="auth-footer">
          <span>{{ t('auth.register.hasAccount') }}</span>
          <button
            type="button"
            class="text-action"
            @click="switchMode('login')"
          >
            {{ t('auth.register.switchToLogin') }}
          </button>
        </div>
      </form>
    </template>

    <!-- Privacy Policy Reader Modal -->
    <Dialog
      v-model="privacyDialogOpen"
      size="2xl"
      :title="t('site.privacy.title')"
    >
      <!-- eslint-disable vue/no-v-html -->
      <div
        class="prose prose-sm dark:prose-invert max-h-[60vh] max-w-none overflow-y-auto"
        v-html="renderedPrivacyPolicy"
      />
      <!-- eslint-enable vue/no-v-html -->
      <template #footer>
        <Button
          type="button"
          @click="privacyDialogOpen = false"
        >
          {{ t('auth.register.acknowledge') }}
        </Button>
      </template>
    </Dialog>
  </div>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref, watch } from 'vue'
import axios from 'axios'
import { ArrowRight, BarChart3, KeyRound, LogOut } from 'lucide-vue-next'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import { marked } from 'marked'
import { useAuthStore } from '@/stores/auth'
import { useToast } from '@/composables/useToast'
import { useI18n } from '@/i18n'
import { authApi, type RegisterRequest, type RegistrationPrivacyPolicySettings } from '@/api/auth'
import { oauthApi, type OAuthProviderInfo } from '@/api/oauth'
import { getOAuthIcon } from '@/utils/oauth-icons'
import { getClientDeviceId } from '@/utils/deviceId'
import { getApiUrl } from '@/utils/url'
import { navigateAfterLogin } from '@/features/auth/utils/loginRedirect'
import { safeInternalNavigationPath } from '@/utils/navigationSecurity'
import { isDemoMode, DEMO_ACCOUNTS } from '@/config/demo'
import { parseApiError } from '@/utils/errorParser'
import { sanitizeHtml, sanitizeMarkdown } from '@/utils/sanitize'
import {
  getPasswordPolicyHint,
  getPasswordPolicyPlaceholder,
  normalizePasswordPolicyLevel,
  validatePasswordByPolicy,
  type PasswordPolicyLevel
} from '@/utils/passwordPolicy'
import { Dialog } from '@/components/ui'
import Button from '@/components/ui/button.vue'
import Checkbox from '@/components/ui/checkbox.vue'
import TurnstileWidget from './TurnstileWidget.vue'

interface Props {
  siteName?: string
  dashboardPath: string
}

withDefaults(defineProps<Props>(), {
  siteName: 'UpToken'
})

const authStore = useAuthStore()
const router = useRouter()
const route = useRoute()
const { success: showSuccess, warning: showWarning, error: showError } = useToast()
const { t, locale } = useI18n()

const isZh = computed(() => locale.value?.toLowerCase().startsWith('zh') ?? true)
const signedInEyebrow = computed(() => (isZh.value ? '当前已登录' : 'Signed in'))
const welcomeBackTitle = computed(() => (isZh.value ? '欢迎回来' : 'Welcome back'))
const walletShortLabel = computed(() => (isZh.value ? '钱包' : 'Wallet'))

const userDisplayName = computed(
  () => authStore.user?.username?.trim() || authStore.user?.email?.trim() || 'User'
)
const userSubline = computed(() => {
  const email = authStore.user?.email?.trim()
  const username = authStore.user?.username?.trim()
  return email && email !== username ? email : ''
})
const userInitial = computed(() => userDisplayName.value.slice(0, 1).toUpperCase())
const userRoleLabel = computed(() => {
  if (authStore.isAdmin) return t('auth.role.admin')
  if (authStore.isAuditAdmin) return t('auth.role.auditAdmin')
  return t('auth.role.user')
})
const quickLinks = computed(() =>
  authStore.canAccessAdmin
    ? { keysPath: '/admin/keys', usagePath: '/admin/usage' }
    : { keysPath: '/dashboard/api-keys', usagePath: '/dashboard/usage' }
)

const loggingOut = ref(false)
async function handleLogout() {
  if (loggingOut.value) return
  loggingOut.value = true
  try {
    await authStore.logout()
  } finally {
    loggingOut.value = false
  }
}

const isDemo = computed(() => isDemoMode())
const activeMode = ref<'login' | 'register'>('login')

// Auth & Registration server settings
const allowRegistration = ref(false)
const requireEmailVerification = ref(false)
const emailConfigured = ref(false)
const passwordPolicyLevel = ref<PasswordPolicyLevel>('weak')
const turnstileEnabled = ref(false)
const turnstileSiteKeyRaw = ref<string | null>(null)
const privacyPolicy = ref<RegistrationPrivacyPolicySettings>({
  enabled: false,
  format: 'markdown',
  content: '',
  version: ''
})

// LDAP & Local settings
const PREFERRED_AUTH_TYPE_KEY = 'aether_preferred_auth_type'
function getStoredAuthType(): 'local' | 'ldap' {
  const stored = localStorage.getItem(PREFERRED_AUTH_TYPE_KEY)
  return stored === 'ldap' || stored === 'local' ? stored : 'local'
}
const authType = ref<'local' | 'ldap'>(getStoredAuthType())
const localEnabled = ref(true)
const ldapEnabled = ref(false)
const ldapExclusive = ref(false)
const oauthProviders = ref<OAuthProviderInfo[]>([])
const loginFormEl = ref<HTMLFormElement | null>(null)

watch(authType, (newType) => {
  localStorage.setItem(PREFERRED_AUTH_TYPE_KEY, newType)
})

const showAuthTypeTabs = computed(
  () => localEnabled.value && ldapEnabled.value && !ldapExclusive.value
)

// Login form state
const loginForm = ref({
  email: '',
  password: ''
})

function fillDemoAccount(type: 'admin' | 'user') {
  const account = DEMO_ACCOUNTS[type]
  loginForm.value.email = account.email
  loginForm.value.password = account.password
}

function readCurrentLoginCredentials(event?: Event): { email: string; password: string } {
  const formElement = event?.currentTarget instanceof HTMLFormElement
    ? event.currentTarget
    : loginFormEl.value

  const emailInput = formElement?.elements.namedItem('username')
  const passwordInput = formElement?.elements.namedItem('password')

  const email = emailInput instanceof HTMLInputElement
    ? emailInput.value.trim()
    : loginForm.value.email.trim()
  const password = passwordInput instanceof HTMLInputElement
    ? passwordInput.value
    : loginForm.value.password

  loginForm.value.email = email
  loginForm.value.password = password

  return { email, password }
}

function consumeStoredRedirectPath(): string | null {
  const redirectPath = sessionStorage.getItem('redirectPath')
  if (redirectPath) {
    sessionStorage.removeItem('redirectPath')
  }
  const safePath = safeInternalNavigationPath(redirectPath)
  return safePath === '/' ? null : safePath
}

async function handleLogin(event?: Event) {
  const { email, password } = readCurrentLoginCredentials(event)
  if (!email || !password) {
    showWarning(t('auth.login.required'))
    return
  }

  const ok = await authStore.login(email, password, authType.value)
  if (ok) {
    const targetPath = consumeStoredRedirectPath() ?? (authStore.canAccessAdmin ? '/admin/dashboard' : '/dashboard')
    await navigateAfterLogin(router, targetPath)
    showSuccess(t('auth.login.successRedirecting'))
  } else {
    showError(authStore.error || t('auth.login.failed'))
  }
}

function handleOAuthLogin(providerType: string) {
  const authorizeUrl = new URL(
    getApiUrl(`/api/oauth/${providerType}/authorize`),
    window.location.origin
  )
  authorizeUrl.searchParams.set('client_device_id', getClientDeviceId())
  window.location.href = authorizeUrl.toString()
}

// Register form state
const INVITE_CODE_STORAGE_KEY = 'aether_invite_code'
const formNonce = ref(Math.random().toString(36).slice(2, 10))
const regForm = ref({
  email: '',
  username: '',
  password: '',
  confirmPassword: ''
})

const regLoading = ref(false)
const regLoadingText = ref(t('auth.register.submit'))
const isSendingCode = ref(false)
const emailVerified = ref(false)
const emailVerificationToken = ref('')
const verificationError = ref(false)
const codeSentAt = ref<number | null>(null)
const cooldownSeconds = ref(0)
const expireMinutes = ref(5)
let cooldownTimer: number | null = null
let emailCheckTimer: number | null = null

const codeInputRefs = ref<(HTMLInputElement | null)[]>([])
const codeDigits = ref<string[]>(['', '', '', '', '', ''])

function setCodeInputRef(index: number, el: HTMLInputElement | null) {
  codeInputRefs.value[index] = el
}

type TurnstileAction = 'send_verification_code' | 'register'
const turnstileToken = ref('')
const turnstileWidgetRef = ref<InstanceType<typeof TurnstileWidget> | null>(null)
const turnstileSiteKey = computed(() => turnstileSiteKeyRaw.value || '')
const turnstileRequired = computed(() => !!turnstileEnabled.value && !!turnstileSiteKey.value)
const currentTurnstileAction = computed<TurnstileAction>(() =>
  requireEmailVerification.value && !emailVerified.value ? 'send_verification_code' : 'register'
)

function resetTurnstile() {
  turnstileToken.value = ''
  turnstileWidgetRef.value?.reset()
}

function handleTurnstileError(message: string) {
  showError(message, t('auth.register.turnstile'))
}

const inviteCode = ref('')
const inviteCodeError = ref('')
let inviteValidationSequence = 0
const privacyAccepted = ref(false)
const privacyDialogOpen = ref(false)
const privacyPolicyEnabled = computed(() => !!privacyPolicy.value?.enabled)
const privacyPolicyVersion = computed(() => privacyPolicy.value?.version || '1')

const renderedPrivacyPolicy = computed(() => {
  const policy = privacyPolicy.value
  if (!policy?.content) return `<p>${t('site.privacy.empty')}</p>`
  if (policy.format === 'html') return sanitizeHtml(policy.content)
  return sanitizeMarkdown(marked(policy.content) as string)
})

function loadInviteCode(): string {
  inviteValidationSequence++
  if (typeof window === 'undefined') return ''
  const fromQuery = new URLSearchParams(window.location.search).get('invite')
  let cached = ''
  try { cached = localStorage.getItem(INVITE_CODE_STORAGE_KEY) || '' } catch { /* ignore */ }
  const normalized = (fromQuery || cached).trim().toUpperCase()
  if (!normalized) return ''
  try { localStorage.setItem(INVITE_CODE_STORAGE_KEY, normalized) } catch { /* ignore */ }
  return normalized
}

function updateInviteCode(value: string) {
  if (regLoading.value) return
  inviteValidationSequence++
  inviteCode.value = value.trim().toUpperCase()
  inviteCodeError.value = ''
  try {
    if (inviteCode.value) localStorage.setItem(INVITE_CODE_STORAGE_KEY, inviteCode.value)
    else localStorage.removeItem(INVITE_CODE_STORAGE_KEY)
  } catch { /* ignore */ }
  const url = new URL(window.location.href)
  if (url.searchParams.has('invite')) {
    url.searchParams.delete('invite')
    window.history.replaceState(window.history.state, '', url)
  }
}

function cleanupInviteCodeAfterRegistration() {
  inviteValidationSequence++
  inviteCode.value = ''
  inviteCodeError.value = ''
  try { localStorage.removeItem(INVITE_CODE_STORAGE_KEY) } catch { /* ignore */ }
  const url = new URL(window.location.href)
  url.searchParams.delete('invite')
  window.history.replaceState(window.history.state, '', url)
}

async function validateInviteCode(): Promise<boolean> {
  const sequence = ++inviteValidationSequence
  const code = inviteCode.value
  if (!code) {
    inviteCodeError.value = ''
    return true
  }
  try {
    const result = await authApi.validateInviteCode(code)
    if (sequence !== inviteValidationSequence || inviteCode.value !== code) return false
    inviteCodeError.value = result.valid ? '' : (result.reason || t('auth.register.invalidInviteCode'))
    return result.valid
  } catch {
    if (sequence === inviteValidationSequence && inviteCode.value === code) {
      inviteCodeError.value = t('auth.register.inviteCodeCheckFailed')
    }
    return false
  }
}

const usernameRegex = /^[a-zA-Z0-9_.-]+$/
const usernameError = computed(() => {
  const username = regForm.value.username.trim()
  if (!username) return ''
  if (username.length < 3) return t('auth.register.usernameTooShort')
  if (username.length > 30) return t('auth.register.usernameTooLong')
  if (!usernameRegex.test(username)) return t('auth.register.usernameInvalid')
  return ''
})

const passwordHint = computed(() => getPasswordPolicyHint(passwordPolicyLevel.value))
const passwordError = computed(() =>
  validatePasswordByPolicy(regForm.value.password, passwordPolicyLevel.value)
)

const canSendCode = computed(() => {
  if (!regForm.value.email || cooldownSeconds.value > 0) return false
  if (
    turnstileRequired.value &&
    currentTurnstileAction.value === 'send_verification_code' &&
    !turnstileToken.value
  ) return false
  return true
})

const sendCodeButtonText = computed(() => {
  if (isSendingCode.value) return t('auth.register.sendingCode')
  if (emailVerified.value) return t('auth.register.verified')
  if (cooldownSeconds.value > 0) return `${cooldownSeconds.value}s`
  if (codeSentAt.value) return t('auth.register.resendCode')
  return t('auth.register.sendCode')
})

const canSubmitRegister = computed(() => {
  if (!regForm.value.username || !regForm.value.password || !regForm.value.confirmPassword) return false
  if (usernameError.value || passwordError.value) return false
  if (regForm.value.password !== regForm.value.confirmPassword) return false
  if (requireEmailVerification.value && (!regForm.value.email || !emailVerified.value)) return false
  if (
    turnstileRequired.value &&
    currentTurnstileAction.value === 'register' &&
    !turnstileToken.value
  ) return false
  if (privacyPolicyEnabled.value && !privacyAccepted.value) return false
  return true
})

function startCooldown(seconds: number) {
  if (cooldownTimer !== null) window.clearInterval(cooldownTimer)
  cooldownSeconds.value = seconds
  cooldownTimer = window.setInterval(() => {
    cooldownSeconds.value--
    if (cooldownSeconds.value <= 0 && cooldownTimer !== null) {
      window.clearInterval(cooldownTimer)
      cooldownTimer = null
    }
  }, 1000)
}

function clearCodeInputs() {
  codeDigits.value = ['', '', '', '', '', '']
  codeInputRefs.value[0]?.focus()
}

function handleCodeInput(index: number, event: Event) {
  const input = event.target as HTMLInputElement
  const value = input.value
  if (!/^\d*$/.test(value)) {
    input.value = codeDigits.value[index]
    return
  }
  codeDigits.value[index] = value
  if (value && index < 5) {
    codeInputRefs.value[index + 1]?.focus()
  }
  const fullCode = codeDigits.value.join('')
  if (fullCode.length === 6 && /^\d+$/.test(fullCode)) {
    void handleCodeComplete(fullCode)
  }
}

function handleCodeKeyDown(index: number, event: KeyboardEvent) {
  if (event.key === 'Backspace') {
    if (!codeDigits.value[index] && index > 0) {
      codeInputRefs.value[index - 1]?.focus()
      codeDigits.value[index - 1] = ''
    } else {
      codeDigits.value[index] = ''
    }
  } else if (event.key === 'ArrowLeft' && index > 0) {
    codeInputRefs.value[index - 1]?.focus()
  } else if (event.key === 'ArrowRight' && index < 5) {
    codeInputRefs.value[index + 1]?.focus()
  }
}

function handleCodePaste(event: ClipboardEvent) {
  event.preventDefault()
  const pasted = (event.clipboardData?.getData('text') || '').replace(/\D/g, '').slice(0, 6)
  if (!pasted) return
  for (let i = 0; i < 6; i++) {
    codeDigits.value[i] = pasted[i] || ''
  }
  const nextEmpty = codeDigits.value.findIndex((d) => !d)
  codeInputRefs.value[nextEmpty >= 0 ? nextEmpty : 5]?.focus()
  if (pasted.length === 6) {
    void handleCodeComplete(pasted)
  }
}

async function handleSendCode() {
  if (!regForm.value.email) {
    showError(t('auth.register.emailRequired'))
    return
  }
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(regForm.value.email)) {
    showError(t('auth.register.emailInvalid'), t('auth.register.emailFormatError'))
    return
  }
  isSendingCode.value = true
  try {
    const response = await authApi.sendVerificationCode(
      regForm.value.email,
      turnstileRequired.value ? turnstileToken.value : undefined
    )
    if (response.success) {
      emailVerificationToken.value = response.verification_token
      resetTurnstile()
      codeSentAt.value = Date.now()
      if (response.expire_minutes) expireMinutes.value = response.expire_minutes
      showSuccess(t('auth.register.codeSent', { minutes: expireMinutes.value }), t('auth.register.codeSentTitle'))
      startCooldown(60)
      await nextTick()
      codeInputRefs.value[0]?.focus()
    } else {
      resetTurnstile()
      showError(response.message || t('auth.register.tryAgainLater'), t('auth.register.sendFailed'))
    }
  } catch (error: unknown) {
    resetTurnstile()
    showError(parseApiError(error, t('auth.register.networkRetry')), t('auth.register.sendFailed'))
  } finally {
    isSendingCode.value = false
    resetTurnstile()
  }
}

async function handleCodeComplete(code: string) {
  if (!regForm.value.email || code.length !== 6 || emailVerified.value) return
  regLoading.value = true
  regLoadingText.value = t('auth.register.verifying')
  verificationError.value = false
  try {
    if (!emailVerificationToken.value) {
      verificationError.value = true
      showError(t('auth.register.codeRetry'), t('auth.register.verifyFailed'))
      return
    }
    const response = await authApi.verifyEmail(
      regForm.value.email,
      code,
      emailVerificationToken.value
    )
    if (response.success) {
      emailVerified.value = true
      showSuccess(t('auth.register.emailVerified'), t('auth.register.verifySuccess'))
    } else {
      verificationError.value = true
      showError(response.message || t('auth.register.codeInvalid'), t('auth.register.verifyFailed'))
      clearCodeInputs()
    }
  } catch (error: unknown) {
    verificationError.value = true
    showError(parseApiError(error, t('auth.register.codeRetry')), t('auth.register.verifyFailed'))
    clearCodeInputs()
  } finally {
    regLoading.value = false
  }
}

async function handleRegisterSubmit() {
  if (regForm.value.password !== regForm.value.confirmPassword) {
    showError(t('auth.register.passwordMismatch'), t('auth.register.passwordError'))
    return
  }
  if (passwordError.value) {
    showError(passwordError.value, t('auth.register.passwordError'))
    return
  }
  if (requireEmailVerification.value && !emailVerified.value) {
    showError(t('auth.register.completeEmailVerification'))
    return
  }
  if (
    turnstileRequired.value &&
    currentTurnstileAction.value === 'register' &&
    !turnstileToken.value
  ) {
    showError(t('auth.register.completeTurnstile'))
    return
  }
  if (privacyPolicyEnabled.value && !privacyAccepted.value) {
    showError(t('auth.register.agreePrivacy'))
    return
  }

  regLoading.value = true
  regLoadingText.value = t('auth.register.submitting')

  try {
    if (!(await validateInviteCode())) return
    const registerData: RegisterRequest = {
      username: regForm.value.username,
      password: regForm.value.password
    }
    if (regForm.value.email && regForm.value.email.trim()) {
      registerData.email = regForm.value.email
    }
    if (requireEmailVerification.value && emailVerificationToken.value) {
      registerData.email_verification_token = emailVerificationToken.value
    }
    if (turnstileRequired.value && currentTurnstileAction.value === 'register') {
      registerData.turnstile_token = turnstileToken.value
    }
    if (inviteCode.value) {
      registerData.invite_code = inviteCode.value
    }
    if (privacyPolicyEnabled.value) {
      registerData.privacy_policy_accepted = privacyAccepted.value
      registerData.privacy_policy_version = privacyPolicyVersion.value
    }

    const response = await authApi.register(registerData)
    const registeredUsername = regForm.value.username
    cleanupInviteCodeAfterRegistration()
    showSuccess(response.message || t('auth.register.successMessage'), t('auth.register.successTitle'))
    resetRegisterForm()
    loginForm.value.email = registeredUsername
    activeMode.value = 'login'
  } catch (error: unknown) {
    resetTurnstile()
    if (axios.isAxiosError(error) && error.response?.data?.code === 'INVITE_INVALID') {
      inviteCodeError.value = parseApiError(error, t('auth.register.invalidInviteCode'))
    }
    showError(parseApiError(error, t('auth.register.submitRetry')), t('auth.register.submitFailed'))
  } finally {
    regLoading.value = false
    resetTurnstile()
  }
}

function resetRegisterForm() {
  regForm.value = { email: '', username: '', password: '', confirmPassword: '' }
  emailVerified.value = false
  emailVerificationToken.value = ''
  verificationError.value = false
  isSendingCode.value = false
  codeSentAt.value = null
  cooldownSeconds.value = 0
  inviteCode.value = loadInviteCode()
  inviteCodeError.value = ''
  privacyAccepted.value = false
  formNonce.value = Math.random().toString(36).slice(2, 10)
  codeDigits.value = ['', '', '', '', '', '']
  if (cooldownTimer !== null) {
    window.clearInterval(cooldownTimer)
    cooldownTimer = null
  }
  resetTurnstile()
}

function switchMode(mode: 'login' | 'register') {
  if (mode === 'register' && !allowRegistration.value) return
  activeMode.value = mode
  if (mode === 'register') {
    inviteCode.value = loadInviteCode()
    void validateInviteCode()
  }
}

watch(
  () => regForm.value.email,
  (newEmail, oldEmail) => {
    if (newEmail !== oldEmail) {
      emailVerified.value = false
      emailVerificationToken.value = ''
      verificationError.value = false
      codeSentAt.value = null
      cooldownSeconds.value = 0
      codeDigits.value = ['', '', '', '', '', '']
      if (cooldownTimer !== null) {
        window.clearInterval(cooldownTimer)
        cooldownTimer = null
      }
    }
    if (emailCheckTimer !== null) window.clearTimeout(emailCheckTimer)
  }
)

watch(currentTurnstileAction, () => {
  resetTurnstile()
})

onMounted(async () => {
  try {
    const [regSettings, authSettings, providers] = await Promise.all([
      authApi.getRegistrationSettings(),
      authApi.getAuthSettings(),
      oauthApi.getProviders().catch(() => [])
    ])

    allowRegistration.value = !!regSettings.enable_registration
    requireEmailVerification.value = !!regSettings.require_email_verification
    emailConfigured.value = !!regSettings.email_configured
    passwordPolicyLevel.value = normalizePasswordPolicyLevel(regSettings.password_policy_level)
    turnstileEnabled.value = !!regSettings.turnstile_enabled
    turnstileSiteKeyRaw.value = regSettings.turnstile_site_key || null
    privacyPolicy.value = regSettings.privacy_policy ?? {
      enabled: false,
      format: 'markdown',
      content: '',
      version: ''
    }

    localEnabled.value = authSettings.local_enabled
    ldapEnabled.value = authSettings.ldap_enabled
    ldapExclusive.value = authSettings.ldap_exclusive
    if (ldapExclusive.value) {
      allowRegistration.value = false
    }

    if (authSettings.ldap_exclusive) {
      authType.value = 'ldap'
    } else if (!authSettings.local_enabled && authSettings.ldap_enabled) {
      authType.value = 'ldap'
    } else {
      authType.value = 'local'
    }

    oauthProviders.value = providers

    if (allowRegistration.value && (route.path === '/register' || typeof route.query.invite === 'string')) {
      switchMode('register')
    }
  } catch {
    allowRegistration.value = false
    requireEmailVerification.value = false
    emailConfigured.value = false
    localEnabled.value = true
    ldapEnabled.value = false
    ldapExclusive.value = false
    authType.value = 'local'
    oauthProviders.value = []
  }
})

onUnmounted(() => {
  if (cooldownTimer !== null) window.clearInterval(cooldownTimer)
  if (emailCheckTimer !== null) window.clearTimeout(emailCheckTimer)
})
</script>

<style scoped>
.inline-auth-panel {
  width: 100%;
}

/* Authenticated editorial welcome-back view */
.session-eyebrow {
  display: inline-flex;
  align-items: center;
  gap: 8px;
  font-family: var(--sans-serif);
  font-size: 13px;
  color: var(--muted-foreground);
  letter-spacing: 0.02em;
  margin-bottom: 8px;
}

.session-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  background: #10b981;
  box-shadow: 0 0 0 3px rgba(16, 185, 129, 0.16);
}

.signed-in-heading {
  margin-bottom: 22px;
}

.identity-strip {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 14px 16px;
  margin-bottom: 20px;
  border-radius: 13px;
  border: 1px solid rgba(61, 57, 41, 0.12);
  background: rgba(255, 255, 255, 0.72);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  box-shadow: 0 1px 2px rgba(61, 57, 41, 0.04);
}

.dark .identity-strip {
  border-color: rgba(227, 224, 211, 0.12);
  background: rgba(48, 48, 46, 0.68);
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
}

.identity-avatar {
  width: 44px;
  height: 44px;
  border-radius: 11px;
  background: color-mix(in oklch, var(--primary) 13%, transparent);
  color: var(--primary);
  font-family: var(--serif);
  font-size: 19px;
  font-weight: 600;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
}

.identity-meta {
  min-width: 0;
  flex: 1;
}

.identity-name {
  font-family: var(--sans-serif);
  font-size: 15.5px;
  font-weight: 600;
  color: #191919;
  line-height: 1.3;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.dark .identity-name {
  color: #faf9f5;
}

.identity-sub {
  font-family: var(--sans-serif);
  font-size: 13px;
  color: var(--muted-foreground);
  margin-top: 2px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.identity-role {
  flex-shrink: 0;
  padding: 4px 10px;
  border-radius: 999px;
  border: 1px solid rgba(61, 57, 41, 0.11);
  background: rgba(61, 57, 41, 0.045);
  font-family: var(--sans-serif);
  font-size: 12px;
  font-weight: 500;
  color: var(--muted-foreground);
}

.dark .identity-role {
  border-color: rgba(227, 224, 211, 0.12);
  background: rgba(255, 255, 255, 0.05);
}

.dashboard-cta {
  gap: 8px;
}

.dashboard-cta .cta-arrow {
  transition: transform 180ms ease;
}

.dashboard-cta:hover .cta-arrow {
  transform: translateX(3px);
}

.quick-links-grid {
  display: grid;
  grid-template-columns: repeat(2, 1fr);
  gap: 10px;
  margin-top: 12px;
}

.quick-link-btn {
  height: 44px;
  padding: 0 14px;
  border-radius: 11px;
  border: 1px solid rgba(61, 57, 41, 0.13);
  background: rgba(255, 255, 255, 0.65);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  color: var(--foreground);
  font-family: var(--sans-serif);
  font-size: 13.5px;
  font-weight: 500;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  transition: all 160ms ease;
}

.dark .quick-link-btn {
  border-color: rgba(227, 224, 211, 0.13);
  background: rgba(48, 48, 46, 0.58);
}

.quick-link-btn:hover {
  background: #ffffff;
  border-color: color-mix(in oklch, var(--primary) 45%, transparent);
  color: var(--primary);
  transform: translateY(-1px);
}

.dark .quick-link-btn:hover {
  background: #363633;
}

.footer-nav-links {
  display: inline-flex;
  align-items: center;
  flex-wrap: wrap;
  gap: 16px;
}

.footer-muted-link {
  font-size: 13.5px;
  color: var(--muted-foreground);
  transition: color 150ms ease;
  white-space: nowrap;
}

.footer-muted-link:hover {
  color: var(--primary);
}

.logout-action {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border: none;
  background: transparent;
  color: var(--muted-foreground);
  font-family: var(--sans-serif);
  font-size: 13.5px;
  font-weight: 500;
  cursor: pointer;
  padding: 0;
  transition: color 150ms ease;
}

.logout-action:hover:not(:disabled) {
  color: var(--primary);
}

.logout-action:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

/* Editorial serif heading switcher (replaces stiff modal tab bar) */
.editorial-switch {
  display: flex;
  align-items: baseline;
  gap: 32px;
  margin-bottom: 12px;
}

.editorial-tab {
  font-family: var(--serif);
  font-size: 35px;
  font-weight: 500;
  letter-spacing: -0.025em;
  line-height: 1.2;
  color: var(--muted-foreground);
  background: transparent;
  border: none;
  padding: 0 0 10px;
  cursor: pointer;
  position: relative;
  transition: color 180ms ease;
}

.editorial-tab::after {
  content: '';
  position: absolute;
  left: 0;
  bottom: 0;
  width: 100%;
  height: 2px;
  border-radius: 2px;
  background: var(--primary);
  transform: scaleX(0);
  transform-origin: left;
  transition: transform 240ms cubic-bezier(0.22, 1, 0.36, 1);
}

.editorial-tab:hover:not(.active) {
  color: var(--foreground);
}

.editorial-tab.active {
  color: #191919;
  font-weight: 600;
}

.dark .editorial-tab.active {
  color: #faf9f5;
}

.editorial-tab.active::after {
  transform: scaleX(1);
}

.form-pane {
  animation: paneIn 240ms ease both;
}

.register-pane {
  max-height: calc(100vh - 210px);
  overflow-y: auto;
  padding-right: 4px;
}

@keyframes paneIn {
  from {
    opacity: 0;
    transform: translateY(6px);
  }
  to {
    opacity: 1;
    transform: translateY(0);
  }
}

.auth-desc {
  font-family: var(--sans-serif);
  font-size: 15px;
  color: var(--muted-foreground);
  line-height: 1.6;
  margin-bottom: 24px;
}

form[data-oauth-count='0'] .auth-desc {
  margin-bottom: 28px;
}

form[data-oauth-count='0'] .field {
  margin-bottom: 18px;
}

form[data-oauth-count='0'] .editorial-input {
  height: 48px;
}

form[data-oauth-count='0'] .primary-btn {
  margin-top: 10px;
}

/* Demo Mode Box */
.demo-box {
  border-radius: 10px;
  border: 1px solid color-mix(in oklch, var(--primary) 24%, transparent);
  background: color-mix(in oklch, var(--primary) 6%, transparent);
  padding: 10px 12px;
  margin-bottom: 18px;
}

.demo-title {
  font-family: var(--sans-serif);
  font-size: 12px;
  font-weight: 500;
  color: var(--foreground);
  margin-bottom: 6px;
}

.demo-list {
  display: flex;
  flex-direction: column;
  gap: 5px;
}

.demo-item {
  display: flex;
  align-items: center;
  gap: 8px;
  font-size: 12px;
  color: var(--muted-foreground);
  background: transparent;
  border: none;
  cursor: pointer;
  text-align: left;
  padding: 0;
  transition: color 150ms ease;
}

.demo-item:hover {
  color: var(--foreground);
}

.demo-badge {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 16px;
  height: 16px;
  border-radius: 4px;
  background: var(--muted);
  color: var(--muted-foreground);
  font-size: 10px;
  font-weight: 700;
}

.demo-badge-primary {
  background: color-mix(in oklch, var(--primary) 20%, transparent);
  color: var(--primary);
}

/* Adaptive OAuth Grid (1 / 2 / 3 cols) */
.oauth-grid {
  display: grid;
  grid-template-columns: repeat(3, 1fr);
  gap: 8px;
  margin-bottom: 18px;
}

.oauth-grid[data-cols='1'] {
  grid-template-columns: 1fr;
}

.oauth-grid[data-cols='2'] {
  grid-template-columns: repeat(2, 1fr);
}

.oauth-btn {
  height: 46px;
  padding: 0 12px;
  border-radius: 11px;
  border: 1px solid rgba(61, 57, 41, 0.14);
  background: rgba(255, 255, 255, 0.72);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  color: var(--foreground);
  font-family: var(--sans-serif);
  font-size: 13.5px;
  font-weight: 500;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  gap: 7px;
  cursor: pointer;
  box-shadow: 0 1px 2px rgba(61, 57, 41, 0.04);
  transition: all 160ms ease;
  min-width: 0;
}

.dark .oauth-btn {
  border-color: rgba(227, 224, 211, 0.14);
  background: rgba(48, 48, 46, 0.65);
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
}

.oauth-btn:hover {
  background: #ffffff;
  border-color: color-mix(in oklch, var(--primary) 48%, transparent);
  transform: translateY(-1px);
}

.dark .oauth-btn:hover {
  background: #363633;
}

.oauth-icon {
  width: 16px;
  height: 16px;
  flex-shrink: 0;
  display: inline-flex;
  align-items: center;
  justify-content: center;
}

.oauth-icon :deep(svg) {
  width: 100%;
  height: 100%;
}

.divider-row {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 0 0 18px;
  font-size: 12px;
  color: var(--muted-foreground);
}

.divider-row::before,
.divider-row::after {
  content: '';
  flex: 1;
  height: 1px;
  background: rgba(61, 57, 41, 0.1);
}

.dark .divider-row::before,
.dark .divider-row::after {
  background: rgba(227, 224, 211, 0.1);
}

/* Sub tabs for Local / LDAP */
.sub-auth-tabs {
  display: flex;
  gap: 16px;
  border-bottom: 1px solid rgba(61, 57, 41, 0.1);
  margin-bottom: 16px;
}

.dark .sub-auth-tabs {
  border-bottom-color: rgba(227, 224, 211, 0.1);
}

.sub-auth-tab {
  padding: 6px 2px;
  font-size: 12.5px;
  font-weight: 500;
  color: var(--muted-foreground);
  background: transparent;
  border: none;
  border-bottom: 2px solid transparent;
  margin-bottom: -1px;
  cursor: pointer;
  transition: color 150ms ease, border-color 150ms ease;
}

.sub-auth-tab.active {
  color: var(--primary);
  border-bottom-color: var(--primary);
  font-weight: 600;
}

.field {
  margin-bottom: 16px;
}

.field-head {
  display: flex;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 7px;
}

.field-head label {
  font-size: 14px;
  font-weight: 500;
  color: var(--foreground);
}

.required-mark {
  color: var(--error, #ef4444);
  margin-left: 2px;
}

.field-hint-tag {
  font-size: 11.5px;
  color: var(--muted-foreground);
}

.verified-tag {
  font-size: 11.5px;
  color: #10b981;
  font-weight: 500;
}

.muted-action {
  font-size: 12px;
  color: var(--muted-foreground);
  background: transparent;
  border: none;
  cursor: pointer;
  transition: color 150ms ease;
}

.muted-action:hover {
  color: var(--primary);
}

.input-row {
  display: flex;
  gap: 8px;
}

.input-row .editorial-input {
  min-width: 0;
  flex: 1;
}

/* Frosted paper-integrated inputs */
.editorial-input {
  width: 100%;
  height: 46px;
  padding: 0 15px;
  border-radius: 11px;
  border: 1px solid rgba(61, 57, 41, 0.14);
  background: rgba(255, 255, 255, 0.78);
  backdrop-filter: blur(8px);
  -webkit-backdrop-filter: blur(8px);
  color: #191919;
  font-family: var(--sans-serif);
  font-size: 14.5px;
  box-shadow: 0 1px 2px rgba(61, 57, 41, 0.04);
  outline: none;
  transition: border-color 160ms ease, box-shadow 160ms ease, background-color 160ms ease;
}

.dark .editorial-input {
  border-color: rgba(227, 224, 211, 0.14);
  background: rgba(48, 48, 46, 0.72);
  color: #faf9f5;
  box-shadow: 0 1px 3px rgba(0, 0, 0, 0.2);
}

.editorial-input::placeholder {
  color: var(--muted-foreground);
  opacity: 0.78;
}

.editorial-input:focus {
  border-color: color-mix(in oklch, var(--primary) 62%, transparent);
  background: #ffffff;
  box-shadow: 0 0 0 3px color-mix(in oklch, var(--primary) 24%, transparent);
}

.dark .editorial-input:focus {
  background: #32322f;
  box-shadow: 0 0 0 3px color-mix(in oklch, var(--primary) 28%, transparent);
}

.editorial-input.is-error {
  border-color: var(--error, #ef4444);
}

.editorial-input:disabled {
  opacity: 0.6;
  cursor: not-allowed;
}

.send-code-btn {
  flex-shrink: 0;
  height: 46px;
  padding: 0 14px;
  border-radius: 11px;
  border: 1px solid rgba(61, 57, 41, 0.14);
  background: rgba(255, 255, 255, 0.75);
  color: var(--foreground);
  font-family: var(--sans-serif);
  font-size: 13.5px;
  font-weight: 500;
  cursor: pointer;
  white-space: nowrap;
  transition: all 150ms ease;
}

.dark .send-code-btn {
  border-color: rgba(227, 224, 211, 0.14);
  background: rgba(48, 48, 46, 0.7);
}

.send-code-btn:hover:not(:disabled) {
  border-color: color-mix(in oklch, var(--primary) 50%, transparent);
  color: var(--primary);
}

.send-code-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.code-digits-row {
  display: grid;
  grid-template-columns: repeat(6, 1fr);
  gap: 8px;
}

.code-digit-input {
  width: 100%;
  height: 44px;
  text-align: center;
  font-size: 17px;
  font-weight: 600;
  border-radius: 10px;
  border: 1px solid rgba(61, 57, 41, 0.16);
  background: rgba(255, 255, 255, 0.82);
  color: #191919;
  outline: none;
  transition: border-color 150ms ease, box-shadow 150ms ease;
}

.dark .code-digit-input {
  border-color: rgba(227, 224, 211, 0.16);
  background: rgba(48, 48, 46, 0.75);
  color: #faf9f5;
}

.code-digit-input:focus {
  border-color: var(--primary);
  box-shadow: 0 0 0 2px color-mix(in oklch, var(--primary) 24%, transparent);
}

.code-digit-input.is-error {
  border-color: var(--error, #ef4444);
}

.field-error {
  margin-top: 5px;
  font-family: var(--sans-serif);
  font-size: 12px;
  color: var(--error, #ef4444);
}

.field-hint {
  margin-top: 5px;
  font-family: var(--sans-serif);
  font-size: 11.5px;
  color: var(--muted-foreground);
}

.privacy-box {
  margin-bottom: 14px;
  padding: 10px 12px;
  border-radius: 10px;
  border: 1px solid rgba(61, 57, 41, 0.12);
  background: rgba(61, 57, 41, 0.03);
}

.dark .privacy-box {
  border-color: rgba(227, 224, 211, 0.12);
  background: rgba(255, 255, 255, 0.03);
}

.privacy-label {
  display: flex;
  align-items: flex-start;
  gap: 8px;
  font-size: 12.5px;
  color: var(--foreground);
  cursor: pointer;
}

.privacy-ext-link {
  margin-left: 4px;
  font-size: 11.5px;
  color: var(--muted-foreground);
  text-decoration: underline;
  text-underline-offset: 3px;
}

/* Exact project Button.vue default variant */
.primary-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 100%;
  height: 48px;
  margin-top: 8px;
  border: none;
  border-radius: 12px;
  background: var(--primary);
  color: #ffffff;
  font-family: var(--sans-serif);
  font-size: 15px;
  font-weight: 600;
  cursor: pointer;
  transition: background-color 180ms ease, transform 120ms ease, opacity 160ms ease;
}

.primary-btn:hover:not(:disabled) {
  background: color-mix(in oklch, var(--primary) 90%, transparent);
}

.primary-btn:active:not(:disabled) {
  transform: scale(0.985);
}

.primary-btn:disabled {
  opacity: 0.55;
  cursor: not-allowed;
}

.auth-footer {
  margin-top: 24px;
  padding-top: 18px;
  border-top: 1px solid rgba(61, 57, 41, 0.09);
  display: flex;
  align-items: center;
  justify-content: space-between;
  font-size: 13.5px;
  color: var(--muted-foreground);
}

.dark .auth-footer {
  border-top-color: rgba(227, 224, 211, 0.09);
}

.text-action {
  border: none;
  background: none;
  color: var(--primary);
  font-family: var(--sans-serif);
  font-size: 13.5px;
  font-weight: 600;
  cursor: pointer;
  padding: 0;
}

.text-action:hover {
  text-decoration: underline;
}

.contact-admin-hint {
  margin-top: 16px;
  font-family: var(--sans-serif);
  font-size: 12px;
  color: var(--muted-foreground);
  text-align: center;
}
</style>
