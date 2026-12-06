import { readFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { describe, expect, it } from 'vitest'
import { compileStyle, parse } from 'vue/compiler-sfc'

function compileScopedStyles(relativePath: string): string {
  const filename = resolve(process.cwd(), relativePath)
  const source = readFileSync(filename, 'utf-8')
  const { descriptor } = parse(source, { filename })
  return descriptor.styles
    .filter((block) => block.scoped)
    .map((block, index) => {
      const result = compileStyle({
        source: block.content,
        filename,
        id: `data-v-test${index}`,
        scoped: true,
      })
      expect(result.errors).toEqual([])
      return result.code
    })
    .join('\n')
}

describe('Scoped dark mode CSS compilation', () => {
  it.each([
    'src/views/public/Home.vue',
    'src/features/auth/components/InlineAuthPanel.vue',
  ])('never compiles dark-mode rules in %s down to a bare .dark selector', (file) => {
    const css = compileScopedStyles(file)
    // A bare `.dark { ... }` rule would apply directly to `<html class="dark">`
    // (for example setting `html.dark { opacity: 0.04 }`, turning the whole site black).
    expect(css).not.toMatch(/(?:^|[},])\s*\.dark\s*\{/m)
  })

  it('scopes dark-mode descendant selectors in Home.vue and InlineAuthPanel.vue properly', () => {
    const homeCss = compileScopedStyles('src/views/public/Home.vue')
    expect(homeCss).toContain('.dark .home-paper-layer[data-v-test0]')
    expect(homeCss).toContain('.dark .hero-title[data-v-test0]')

    const authCss = compileScopedStyles('src/features/auth/components/InlineAuthPanel.vue')
    expect(authCss).toContain('.dark .editorial-input[data-v-test0]')
    expect(authCss).toContain('.dark .identity-strip[data-v-test0]')
  })
})
