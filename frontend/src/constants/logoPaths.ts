// UpToken Ribbon T (跃升流带) — 9 concentric arc-ribbon paths on 512x512 canvas
export const UPTOKEN_RIBBON_VIEWBOX = '0 0 512 512'

export const UPTOKEN_RIBBON_RIBBONS: readonly string[] = [
  'M 209.3 349.5 A 13.5 13.5 0 0 0 222.8 336 L 222.8 212 A 137.3 137.3 0 0 1 360 74.8 L 439 74.8 L 446 61.3 L 360 61.3 A 150.8 150.8 0 0 0 209.3 212 L 209.3 336 L 209.3 349.5 Z',
  'M 209.3 373.5 A 37.5 37.5 0 0 0 246.8 336 L 246.8 212 A 113.3 113.3 0 0 1 360 98.8 L 431 98.8 L 438 85.3 L 360 85.3 A 126.8 126.8 0 0 0 233.3 212 L 233.3 336 A 24 24 0 0 1 209.3 360 Z',
  'M 209.3 397.5 A 61.5 61.5 0 0 0 270.8 336 L 270.8 212 A 89.3 89.3 0 0 1 360 122.8 L 417 122.8 L 424 109.3 L 360 109.3 A 102.8 102.8 0 0 0 257.3 212 L 257.3 336 A 48 48 0 0 1 209.3 384 Z',
  'M 209.3 421.5 A 85.5 85.5 0 0 0 294.8 336 L 294.8 212 A 65.3 65.3 0 0 1 360 146.8 L 399 146.8 L 406 133.3 L 360 133.3 A 78.8 78.8 0 0 0 281.3 212 L 281.3 336 A 72 72 0 0 1 209.3 408 Z',
  'M 209.3 445.5 A 109.5 109.5 0 0 0 318.8 336 L 318.8 212 A 41.3 41.3 0 0 1 360 170.8 L 377 170.8 L 384 157.3 L 360 157.3 A 54.8 54.8 0 0 0 305.3 212 L 305.3 336 A 96 96 0 0 1 209.3 432 Z',
  'M 64.8 170.5 A 109.3 109.3 0 0 1 174 61.3 L 300 61.3 A 162.3 162.3 0 0 0 273.5 74.8 L 174 74.8 A 95.8 95.8 0 0 0 78.3 170.5 Z',
  'M 88.8 170.5 A 85.3 85.3 0 0 1 174 85.3 L 258.7 85.3 A 162.3 162.3 0 0 0 243.8 98.8 L 174 98.8 A 71.8 71.8 0 0 0 102.3 170.5 Z',
  'M 112.8 170.5 A 61.3 61.3 0 0 1 174 109.3 L 234.4 109.3 A 162.3 162.3 0 0 0 224.5 122.8 L 174 122.8 A 47.8 47.8 0 0 0 126.3 170.5 Z',
  'M 136.8 170.5 A 37.3 37.3 0 0 1 174 133.3 L 218.1 133.3 A 162.3 162.3 0 0 0 211.4 146.8 L 174 146.8 A 23.8 23.8 0 0 0 150.3 170.5 Z'
]

export const UPTOKEN_RIBBON_CENTERLINES: readonly string[] = [
  'M 209.3 342.8 A 6.8 6.8 0 0 0 216 336 L 216 212 A 144 144 0 0 1 360 68 L 448 68',
  'M 209.3 366.8 A 30.8 30.8 0 0 0 240 336 L 240 212 A 120 120 0 0 1 360 92 L 440 92',
  'M 209.3 390.8 A 54.8 54.8 0 0 0 264 336 L 264 212 A 96 96 0 0 1 360 116 L 426 116',
  'M 209.3 414.8 A 78.8 78.8 0 0 0 288 336 L 288 212 A 72 72 0 0 1 360 140 L 408 140',
  'M 209.3 438.8 A 102.8 102.8 0 0 0 312 336 L 312 212 A 48 48 0 0 1 360 164 L 386 164',
  'M 71.5 170.5 A 102.5 102.5 0 0 1 174 68 L 287.2 68',
  'M 95.5 170.5 A 78.5 78.5 0 0 1 174 92 L 252.8 92',
  'M 119.5 170.5 A 54.5 54.5 0 0 1 174 116 L 231.2 116',
  'M 143.5 170.5 A 30.5 30.5 0 0 1 174 140 L 216.6 140'
]

export const UPTOKEN_RIBBON_FULL_PATH = UPTOKEN_RIBBON_RIBBONS.join(' ')

// Backward-compatible exports used by HeaderLogo, RippleLogo, AetherLineByLineLogo
export const AETHER_LOGO_VIEWBOX = UPTOKEN_RIBBON_VIEWBOX
export const AETHER_SVG_VIEWBOX = UPTOKEN_RIBBON_VIEWBOX

export const AETHER_LOGO_CENTER = {
  x: 256,
  y: 256
}

export const AETHER_SVG_CENTER = {
  x: 256,
  y: 256
}

export const AETHER_LINE_PATHS = [...UPTOKEN_RIBBON_RIBBONS]

export const AETHER_GOLDEN_RATIO = 1.618033988749895

export interface AetherOrderedLine {
  order: number
  sourceIndex: number
  path: string
  progress: number
  centerBias: number
  delayMultiplier: number
}

export const AETHER_DEFAULT_LINE_ORDER = Object.freeze(
  AETHER_LINE_PATHS.map((_, index) => index)
)

const clamp01 = (value: number): number => Math.min(1, Math.max(0, value))

const smoothstep = (value: number): number => {
  const t = clamp01(value)
  return t * t * (3 - 2 * t)
}

export const getAetherAestheticProgress = (
  order: number,
  total = AETHER_LINE_PATHS.length
): number => {
  if (total <= 1) return 1
  const base = order / (total - 1)
  const eased = smoothstep(base)
  return (eased + base / AETHER_GOLDEN_RATIO) / (1 + 1 / AETHER_GOLDEN_RATIO)
}

export const getAetherLineDelayMultiplier = (
  order: number,
  total = AETHER_LINE_PATHS.length
): number => {
  const progress = getAetherAestheticProgress(order, total)
  const centerBias = 1 - Math.abs(progress * 2 - 1)
  return 0.86 + centerBias * 0.22
}

export const buildAetherOrderedLines = (
  order = AETHER_DEFAULT_LINE_ORDER,
  paths = AETHER_LINE_PATHS
): ReadonlyArray<AetherOrderedLine> =>
  Object.freeze(
    order.map((sourceIndex, orderIndex) => {
      const progress = getAetherAestheticProgress(orderIndex, order.length)
      const centerBias = 1 - Math.abs(progress * 2 - 1)

      return Object.freeze({
        order: orderIndex,
        sourceIndex,
        path: paths[sourceIndex],
        progress,
        centerBias,
        delayMultiplier: getAetherLineDelayMultiplier(orderIndex, order.length)
      })
    })
  )

export const AETHER_ORDERED_LINES = buildAetherOrderedLines()

export const getAetherOrderedPaths = (): string[] =>
  AETHER_ORDERED_LINES.map((line) => line.path)

export const AETHER_FULL_PATH = UPTOKEN_RIBBON_FULL_PATH
export const AETHER_LOGO_PATH = UPTOKEN_RIBBON_FULL_PATH
export const AETHER_STROKE_PATHS = [...UPTOKEN_RIBBON_CENTERLINES]
