<template>
  <svg
    :viewBox="UPTOKEN_RIBBON_VIEWBOX"
    xmlns="http://www.w3.org/2000/svg"
    class="uptoken-ribbon-svg"
    aria-hidden="true"
  >
    <defs>
      <linearGradient
        :id="`${uid}-metal`"
        x1="0%"
        y1="100%"
        x2="100%"
        y2="0%"
      >
        <stop
          offset="0%"
          :stop-color="tone.dark"
        />
        <stop
          offset="48%"
          :stop-color="tone.light"
        />
        <stop
          offset="100%"
          :stop-color="tone.base"
        />
      </linearGradient>
      <mask :id="`${uid}-mask`">
        <g
          fill="none"
          stroke="#FFFFFF"
          stroke-width="22"
          stroke-linecap="butt"
        >
          <path
            v-for="(d, idx) in UPTOKEN_RIBBON_CENTERLINES"
            :key="idx"
            :ref="(el) => setMaskRef(idx, el as SVGPathElement | null)"
            :d="d"
          />
        </g>
      </mask>
      <clipPath :id="`${uid}-clip`">
        <path :d="UPTOKEN_RIBBON_FULL_PATH" />
      </clipPath>
    </defs>

    <!-- Subtle blueprint ghost track -->
    <path
      opacity="0.08"
      :d="UPTOKEN_RIBBON_FULL_PATH"
      :fill="tone.base"
      fill-rule="evenodd"
    />

    <!-- Fine-line upward ripples -->
    <path
      class="ripple-echo r1"
      :class="{ active: idleActive }"
      :d="UPTOKEN_RIBBON_FULL_PATH"
      fill="none"
      :stroke="tone.base"
      stroke-width="1.3"
    />
    <path
      class="ripple-echo r2"
      :class="{ active: idleActive }"
      :d="UPTOKEN_RIBBON_FULL_PATH"
      fill="none"
      :stroke="tone.base"
      stroke-width="1.3"
    />

    <!-- Sharp masked ribbon fill -->
    <g :mask="`url(#${uid}-mask)`">
      <path
        :d="UPTOKEN_RIBBON_FULL_PATH"
        :fill="`url(#${uid}-metal)`"
        fill-rule="evenodd"
      />
    </g>

    <!-- Living upward light glints clipped strictly to ribbon geometry -->
    <g
      :clip-path="`url(#${uid}-clip)`"
      fill="none"
      :stroke="tone.pulse"
      stroke-width="16"
      stroke-linecap="round"
    >
      <path
        v-for="(d, idx) in UPTOKEN_RIBBON_CENTERLINES"
        :key="`glint-${idx}`"
        class="glint-stream"
        :class="{ active: idleActive }"
        :style="{ animationDelay: `${(idx * 0.12).toFixed(2)}s` }"
        :d="d"
        pathLength="100"
      />
    </g>
  </svg>
</template>

<script setup lang="ts">
import { computed, nextTick, onMounted, onUnmounted, ref } from 'vue'
import {
  UPTOKEN_RIBBON_CENTERLINES,
  UPTOKEN_RIBBON_FULL_PATH,
  UPTOKEN_RIBBON_VIEWBOX
} from '@/constants/logoPaths'

interface Props {
  isDark?: boolean
  autoStart?: boolean
}

const props = withDefaults(defineProps<Props>(), {
  isDark: false,
  autoStart: true
})

const uid = `uptoken-${Math.random().toString(36).slice(2, 9)}`
const maskRefs = ref<(SVGPathElement | null)[]>([])
const idleActive = ref(false)
let timers: number[] = []
let runToken = 0

const tone = computed(() =>
  props.isDark
    ? { dark: '#a39d90', base: '#dcd7cc', light: '#f4f1ea', pulse: '#ffffff' }
    : { dark: '#191919', base: '#2e2b26', light: '#544f46', pulse: '#e8e4dc' }
)

function setMaskRef(index: number, el: SVGPathElement | null) {
  maskRefs.value[index] = el
}

function clearAllTimers() {
  timers.forEach((id) => window.clearTimeout(id))
  timers = []
}

function schedule(ms: number, token: number, fn: () => void) {
  const id = window.setTimeout(() => {
    if (runToken === token) fn()
  }, ms)
  timers.push(id)
}

function resetMaskHidden() {
  maskRefs.value.forEach((pathEl) => {
    if (!pathEl) return
    const len = pathEl.getTotalLength()
    pathEl.style.transition = 'none'
    pathEl.style.strokeDasharray = `${len}`
    pathEl.style.strokeDashoffset = `${len}`
  })
}

async function replay() {
  clearAllTimers()
  const token = ++runToken
  idleActive.value = false

  await nextTick()
  resetMaskHidden()

  // Force reflow so browser registers dashoffset reset before starting transition
  void maskRefs.value[0]?.getBoundingClientRect()

  schedule(60, token, () => {
    maskRefs.value.forEach((pathEl, idx) => {
      if (!pathEl) return
      const delay = idx < 5 ? idx * 75 : 330 + (idx - 5) * 65
      schedule(delay, token, () => {
        pathEl.style.transition = 'stroke-dashoffset 880ms cubic-bezier(0.22, 1, 0.36, 1)'
        pathEl.style.strokeDashoffset = '0'
      })
    })
  })
}

function startIdleEffects() {
  idleActive.value = true
}

function finishNow() {
  clearAllTimers()
  runToken++
  maskRefs.value.forEach((pathEl) => {
    if (!pathEl) return
    pathEl.style.transition = 'stroke-dashoffset 220ms ease'
    pathEl.style.strokeDashoffset = '0'
  })
  idleActive.value = true
}

onMounted(() => {
  if (props.autoStart) {
    void replay()
  }
})

onUnmounted(() => {
  clearAllTimers()
})

defineExpose({
  replay,
  startIdleEffects,
  finishNow
})
</script>

<style scoped>
.uptoken-ribbon-svg {
  width: 100%;
  height: 100%;
  overflow: visible;
}

@keyframes upRipple {
  0% {
    transform: scale(1) translateY(0px);
    opacity: 0.3;
  }
  100% {
    transform: scale(1.26) translateY(-14px);
    opacity: 0;
  }
}

@keyframes streamGlint {
  0% {
    stroke-dashoffset: 130;
    opacity: 0;
  }
  14% {
    opacity: 0.85;
  }
  62% {
    opacity: 0.85;
  }
  82%,
  100% {
    stroke-dashoffset: -130;
    opacity: 0;
  }
}

.ripple-echo {
  transform-origin: 256px 256px;
  opacity: 0;
  pointer-events: none;
}

.ripple-echo.active {
  animation: upRipple 3.6s cubic-bezier(0.14, 0.65, 0.24, 1) infinite;
}

.ripple-echo.r2.active {
  animation-delay: 1.8s;
}

.glint-stream {
  stroke-dasharray: 24 150;
  stroke-dashoffset: 130;
  opacity: 0;
}

.glint-stream.active {
  animation: streamGlint 3.4s cubic-bezier(0.4, 0, 0.2, 1) infinite;
}
</style>
