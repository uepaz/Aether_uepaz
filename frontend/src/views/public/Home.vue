<template>
  <div
    class="uptoken-home"
    :class="{
      'phase-wordmark': phaseWordmark,
      'phase-split': phaseSplit
    }"
  >
    <!-- Unified single-canvas literary grid (softly faded around center) + paper grain -->
    <div
      class="home-grid-layer"
      aria-hidden="true"
    />
    <div
      class="home-paper-layer"
      aria-hidden="true"
    />

    <!-- Quiet top-left brand lockup (matching TiemposText serif with hero below) -->
    <button
      type="button"
      class="corner-brand"
      :title="displaySiteName"
      @click="playChoreography"
    >
      <HeaderLogo
        size="h-11 w-11"
        class-name="text-[#191919] dark:text-[#faf9f5]"
      />
      <div class="corner-brand-text">
        <div class="corner-brand-name">
          {{ displaySiteName }}
        </div>
        <div class="corner-brand-sub">
          {{ displaySubtitle }}
        </div>
      </div>
    </button>

    <!-- Quiet top-right controls -->
    <div class="corner-actions">
      <button
        type="button"
        class="replay-btn"
        title="Replay Intro"
        @click="playChoreography"
      >
        <RotateCcw class="h-3.5 w-3.5" />
      </button>
      <ThemeModeButton />
      <LanguageSwitcher />
    </div>

    <!-- Subtle skip intro hint during Act 1 -->
    <button
      type="button"
      class="skip-hint"
      @click="skipIntro"
    >
      {{ t('site.home.startNow') }}
    </button>

    <!-- Centered Unified Composition -->
    <main class="viewport">
      <div class="composition">
        <!-- LEFT (Starts dead-center, glides smoothly 222px left on the same unbroken canvas) -->
        <section
          class="brand-stage"
          :aria-label="displaySiteName"
        >
          <div class="logo-box">
            <UpTokenRibbonLogo
              ref="ribbonLogoRef"
              :is-dark="isDark"
              :auto-start="false"
            />
          </div>

          <h1
            class="hero-title"
            :aria-label="`Welcome to ${displaySiteName}`"
          >
            <span>{{ typedPrefix }}</span><span class="brand-accent">{{ typedBrand }}</span><span
              class="cursor"
              :class="{ typing: isTyping }"
            >_</span>
          </h1>

          <div class="brand-copy">
            <p class="hero-desc">
              {{ t('site.home.hero.subtitle') }}<br>
              {{ t('site.home.hero.subtitleLine2') }}
            </p>
          </div>
        </section>

        <!-- RIGHT (Frameless primary Login / Register stage emerging smoothly) -->
        <section
          class="auth-stage"
          :aria-label="t('site.home.login')"
        >
          <InlineAuthPanel
            :site-name="displaySiteName"
            :dashboard-path="dashboardPath"
          />
        </section>
      </div>

      <!-- Quiet bottom ecosystem whisper -->
      <footer
        class="page-footer"
        aria-label="Supported AI Platforms"
      >
        <span>Claude</span>
        <span class="footer-dot" />
        <span>OpenAI</span>
        <span class="footer-dot" />
        <span>Gemini</span>
        <span class="footer-dot" />
        <span>Codex CLI</span>
      </footer>
    </main>
  </div>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref } from 'vue'
import { RotateCcw } from 'lucide-vue-next'
import { useAuthStore } from '@/stores/auth'
import { useDarkMode } from '@/composables/useDarkMode'
import { useSiteInfo } from '@/composables/useSiteInfo'
import { useI18n } from '@/i18n'
import HeaderLogo from '@/components/brand/HeaderLogo.vue'
import UpTokenRibbonLogo from '@/components/brand/UpTokenRibbonLogo.vue'
import LanguageSwitcher from '@/components/common/LanguageSwitcher.vue'
import ThemeModeButton from '@/components/common/ThemeModeButton.vue'
import InlineAuthPanel from '@/features/auth/components/InlineAuthPanel.vue'

const authStore = useAuthStore()
const { isDark } = useDarkMode()
const { siteName, siteSubtitle } = useSiteInfo()
const { t } = useI18n()

const displaySiteName = computed(() => siteName.value?.trim() || 'UpToken')
const displaySubtitle = computed(() => siteSubtitle.value?.trim() || 'AI INFRASTRUCTURE')

const dashboardPath = computed(() =>
  authStore.canAccessAdmin ? '/admin/dashboard' : '/dashboard'
)

const ribbonLogoRef = ref<InstanceType<typeof UpTokenRibbonLogo> | null>(null)

const TYPE_PREFIX = 'Welcome to '
const typedPrefix = ref('')
const typedBrand = ref('')
const isTyping = ref(false)
const phaseWordmark = ref(false)
const phaseSplit = ref(false)

let timers: number[] = []
let runId = 0

function clearTimers() {
  timers.forEach((id) => window.clearTimeout(id))
  timers = []
}

function schedule(ms: number, currentRun: number, fn: () => void) {
  const id = window.setTimeout(() => {
    if (runId === currentRun) fn()
  }, ms)
  timers.push(id)
}

function skipIntro() {
  if (phaseSplit.value) return
  clearTimers()
  runId++
  typedPrefix.value = TYPE_PREFIX
  typedBrand.value = displaySiteName.value
  isTyping.value = false
  phaseWordmark.value = true
  phaseSplit.value = true
  ribbonLogoRef.value?.finishNow()
}

function playChoreography() {
  clearTimers()
  const currentRun = ++runId
  phaseWordmark.value = false
  phaseSplit.value = false
  typedPrefix.value = ''
  typedBrand.value = ''
  isTyping.value = false

  // Respect user reduced-motion preference
  if (typeof window !== 'undefined' && window.matchMedia?.('(prefers-reduced-motion: reduce)').matches) {
    skipIntro()
    return
  }

  // Act 1: UpToken ribbons rise smoothly dead-center
  void ribbonLogoRef.value?.replay()

  // Typewriter reveal for "Welcome to <siteName>"
  schedule(520, currentRun, () => {
    const brandText = displaySiteName.value
    phaseWordmark.value = true
    isTyping.value = true

    let elapsed = 0
    for (let i = 1; i <= TYPE_PREFIX.length; i++) {
      elapsed += 58
      const idx = i
      schedule(elapsed, currentRun, () => {
        typedPrefix.value = TYPE_PREFIX.slice(0, idx)
      })
    }

    elapsed += 90
    for (let j = 1; j <= brandText.length; j++) {
      elapsed += 78
      const idx = j
      schedule(elapsed, currentRun, () => {
        typedBrand.value = brandText.slice(0, idx)
      })
    }

    schedule(elapsed + 60, currentRun, () => {
      isTyping.value = false
    })

    // Act 2 & 3: After typing lands, glide smoothly left while Login/Register emerges on the right
    const splitDelay = Math.max(1600, elapsed + 320)
    schedule(splitDelay, currentRun, () => {
      phaseSplit.value = true
    })

    // Living idle upward light glint & ripple
    schedule(splitDelay + 580, currentRun, () => {
      ribbonLogoRef.value?.startIdleEffects()
    })
  })
}

onMounted(() => {
  playChoreography()
})

onUnmounted(() => {
  clearTimers()
})
</script>

<style scoped>
.uptoken-home {
  position: relative;
  min-height: 100vh;
  width: 100%;
  overflow-x: hidden;
  background-color: var(--background);
  color: var(--foreground);
  transition: background-color 280ms ease, color 280ms ease;
}

/* Unified single-canvas literary grid with radial center breath */
.home-grid-layer {
  position: fixed;
  inset: 0;
  pointer-events: none;
  background-image:
    linear-gradient(rgba(61, 57, 41, 0.038) 1px, transparent 1px),
    linear-gradient(90deg, rgba(61, 57, 41, 0.038) 1px, transparent 1px);
  background-size: 24px 24px;
  -webkit-mask-image: radial-gradient(
    ellipse 52% 58% at 54% 50%,
    rgba(0, 0, 0, 0.22) 0%,
    rgba(0, 0, 0, 0.72) 56%,
    rgba(0, 0, 0, 1) 100%
  );
  mask-image: radial-gradient(
    ellipse 52% 58% at 54% 50%,
    rgba(0, 0, 0, 0.22) 0%,
    rgba(0, 0, 0, 0.72) 56%,
    rgba(0, 0, 0, 1) 100%
  );
  z-index: 0;
}

.dark .home-grid-layer {
  background-image:
    linear-gradient(rgba(250, 249, 245, 0.035) 1px, transparent 1px),
    linear-gradient(90deg, rgba(250, 249, 245, 0.035) 1px, transparent 1px);
}

.home-paper-layer {
  position: fixed;
  inset: 0;
  pointer-events: none;
  background-image: url("data:image/svg+xml,%3Csvg viewBox='0 0 200 200' xmlns='http://www.w3.org/2000/svg'%3E%3Cfilter id='noise'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='0.85' numOctaves='4' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='100%25' height='100%25' filter='url(%23noise)'/%3E%3C/svg%3E");
  opacity: 0.026;
  mix-blend-mode: overlay;
  z-index: 30;
}

.dark .home-paper-layer {
  opacity: 0.04;
  mix-blend-mode: soft-light;
}

/* Floating corner chrome */
.corner-brand {
  position: fixed;
  top: 22px;
  left: 32px;
  z-index: 40;
  display: flex;
  align-items: center;
  gap: 12px;
  background: transparent;
  border: none;
  padding: 0;
  text-align: left;
  cursor: pointer;
  opacity: 0;
  transform: translateY(-6px);
  pointer-events: none;
  transition: opacity 640ms ease 260ms, transform 640ms cubic-bezier(0.22, 1, 0.36, 1) 260ms;
}

.uptoken-home.phase-split .corner-brand {
  opacity: 1;
  transform: translateY(0);
  pointer-events: auto;
}

.corner-brand-text {
  display: flex;
  flex-direction: column;
  justify-content: center;
}

.corner-brand-name {
  font-family: var(--serif);
  font-size: 21px;
  font-weight: 600;
  letter-spacing: -0.02em;
  line-height: 1;
  color: #191919;
}

.dark .corner-brand-name {
  color: #faf9f5;
}

.corner-brand-sub {
  font-family: var(--sans-serif);
  font-size: 10.5px;
  color: var(--muted-foreground);
  margin-top: 4px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}

.corner-actions {
  position: fixed;
  top: 20px;
  right: 28px;
  z-index: 40;
  display: flex;
  align-items: center;
  gap: 4px;
  opacity: 0;
  transform: translateY(-6px);
  pointer-events: none;
  transition: opacity 640ms ease 260ms, transform 640ms cubic-bezier(0.22, 1, 0.36, 1) 260ms;
}

.uptoken-home.phase-split .corner-actions {
  opacity: 1;
  transform: translateY(0);
  pointer-events: auto;
}

.replay-btn {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border-radius: 9px;
  border: 1px solid transparent;
  background: transparent;
  color: var(--muted-foreground);
  cursor: pointer;
  transition: color 160ms ease, background-color 160ms ease, border-color 160ms ease;
}

.replay-btn:hover {
  color: var(--foreground);
  background: rgba(61, 57, 41, 0.06);
}

.dark .replay-btn:hover {
  background: rgba(255, 255, 255, 0.06);
}

.skip-hint {
  position: fixed;
  bottom: 28px;
  left: 50%;
  transform: translateX(-50%);
  font-family: var(--sans-serif);
  font-size: 13px;
  color: var(--muted-foreground);
  letter-spacing: 0.04em;
  background: transparent;
  border: none;
  padding: 6px 12px;
  z-index: 35;
  cursor: pointer;
  user-select: none;
  transition: opacity 360ms ease, color 160ms ease;
}

.skip-hint:hover {
  color: var(--foreground);
}

.uptoken-home.phase-split .skip-hint {
  opacity: 0;
  pointer-events: none;
}

/* Main Centered Single-Canvas Stage */
.viewport {
  position: relative;
  z-index: 10;
  min-height: 100vh;
  width: 100%;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  padding: 84px 36px 68px;
}

/* Generous asymmetric composition: 356px brand + 108px gap + 404px auth = 868px */
.composition {
  width: 100%;
  max-width: 868px;
  display: grid;
  grid-template-columns: 356px 404px;
  column-gap: 108px;
  align-items: center;
}

/* Brand starts dead-center (+256px = 434px - 178px), glides smoothly left */
.brand-stage {
  grid-column: 1;
  display: flex;
  flex-direction: column;
  align-items: center;
  text-align: center;
  transform: translate3d(256px, 0, 0);
  transition: transform 980ms cubic-bezier(0.22, 1, 0.36, 1);
  will-change: transform;
}

.uptoken-home.phase-split .brand-stage {
  transform: translate3d(0, 0, 0);
}

.logo-box {
  width: 336px;
  height: 336px;
  display: flex;
  align-items: center;
  justify-content: center;
  transform: scale(1.18);
  transition: transform 980ms cubic-bezier(0.22, 1, 0.36, 1), margin-bottom 980ms cubic-bezier(0.22, 1, 0.36, 1);
}

.uptoken-home.phase-split .logo-box {
  transform: scale(0.76);
  margin-bottom: -32px;
}

.hero-title {
  margin-top: 20px;
  min-height: 52px;
  font-family: var(--serif);
  font-size: 44px;
  font-weight: 600;
  letter-spacing: -0.02em;
  line-height: 1.15;
  color: #191919;
  white-space: nowrap;
  opacity: 0;
  transform: translateY(10px) scale(1);
  transition: opacity 420ms ease, transform 940ms cubic-bezier(0.22, 1, 0.36, 1);
}

.dark .hero-title {
  color: #faf9f5;
}

.uptoken-home.phase-wordmark .hero-title {
  opacity: 1;
  transform: translateY(0) scale(1);
}

.uptoken-home.phase-split .hero-title {
  opacity: 1;
  transform: translateY(0) scale(0.78);
}

.hero-title .brand-accent {
  color: var(--primary);
}

.cursor {
  font-weight: 400;
  margin-left: 2px;
  color: var(--primary);
  opacity: 0.9;
  animation: cursorBlink 1.05s ease-in-out infinite;
}

.cursor.typing {
  animation: none;
  opacity: 1;
}

@keyframes cursorBlink {
  0%,
  45% {
    opacity: 1;
  }
  50%,
  100% {
    opacity: 0;
  }
}

.brand-copy {
  margin-top: 6px;
  max-width: 332px;
  opacity: 0;
  transform: translateY(10px);
  transition: opacity 720ms ease 360ms, transform 720ms cubic-bezier(0.22, 1, 0.36, 1) 360ms;
}

.uptoken-home.phase-split .brand-copy {
  opacity: 1;
  transform: translateY(0);
}

.hero-desc {
  font-family: var(--sans-serif);
  font-size: 14.5px;
  color: var(--muted-foreground);
  line-height: 1.75;
}

/* Right primary frameless auth stage */
.auth-stage {
  grid-column: 2;
  width: 100%;
  opacity: 0;
  transform: translate3d(28px, 0, 0);
  filter: blur(4px);
  pointer-events: none;
  transition:
    opacity 820ms cubic-bezier(0.22, 1, 0.36, 1) 220ms,
    transform 940ms cubic-bezier(0.22, 1, 0.36, 1) 220ms,
    filter 760ms ease 220ms;
  will-change: transform, opacity, filter;
}

.uptoken-home.phase-split .auth-stage {
  opacity: 1;
  transform: translate3d(0, 0, 0);
  filter: blur(0);
  pointer-events: auto;
}

/* Quiet bottom ecosystem whisper */
.page-footer {
  position: fixed;
  bottom: 26px;
  left: 50%;
  transform: translateX(-50%) translateY(8px);
  z-index: 20;
  display: flex;
  align-items: center;
  gap: 14px;
  font-family: var(--sans-serif);
  font-size: 13px;
  letter-spacing: 0.04em;
  color: var(--muted-foreground);
  opacity: 0;
  pointer-events: none;
  transition: opacity 720ms ease 460ms, transform 720ms ease 460ms;
  white-space: nowrap;
}

.uptoken-home.phase-split .page-footer {
  opacity: 0.78;
  transform: translateX(-50%) translateY(0);
}

.footer-dot {
  width: 3px;
  height: 3px;
  border-radius: 50%;
  background: var(--primary);
  opacity: 0.6;
}

/* Mobile Responsive: seamless vertical stack */
@media (max-width: 960px) {
  .corner-brand {
    top: 18px;
    left: 20px;
  }
  .corner-actions {
    top: 14px;
    right: 16px;
  }
  .viewport {
    padding: 76px 22px 48px;
    justify-content: flex-start;
  }
  .composition {
    max-width: 404px;
    grid-template-columns: 1fr;
    row-gap: 18px;
  }
  .brand-stage {
    grid-column: 1;
    transform: translate3d(0, 22vh, 0);
  }
  .uptoken-home.phase-split .brand-stage {
    transform: translate3d(0, 0, 0);
  }
  .logo-box {
    width: 196px;
    height: 196px;
    transform: scale(1.16);
  }
  .uptoken-home.phase-split .logo-box {
    transform: scale(0.74);
    margin-bottom: -24px;
  }
  .hero-title {
    font-size: 32px;
    min-height: 38px;
    margin-top: 10px;
  }
  .uptoken-home.phase-split .hero-title {
    transform: translateY(0) scale(1);
  }
  .brand-copy {
    display: none;
  }
  .auth-stage {
    grid-column: 1;
    transform: translate3d(0, 24px, 0);
  }
  .page-footer {
    position: static;
    transform: none;
    margin-top: 32px;
  }
  .uptoken-home.phase-split .page-footer {
    transform: none;
  }
}
</style>
