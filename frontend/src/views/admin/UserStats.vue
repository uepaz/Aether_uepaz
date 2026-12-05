<template>
  <main class="space-y-5 px-4 pb-8 sm:px-6 lg:px-0">
    <OverviewToolbar
      :title="t('用户分析', 'User analysis')"
      :range="range"
      :show-range="false"
      :refresh-active="autoRefresh"
      :refresh-title="refreshTitle"
      @update:range="setRange"
      @refresh="toggleAutoRefresh"
    >
      <template #subtitle>
        <div
          class="mt-2 inline-flex items-center rounded-lg border border-border/70 bg-muted/40 p-0.5"
          role="group"
          :aria-label="t('分析维度', 'Analysis view')"
          data-view-mode-switch
        >
          <button
            type="button"
            class="inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-medium transition-colors"
            :class="viewMode === 'users'
              ? 'bg-background text-foreground shadow-xs'
              : 'text-muted-foreground hover:text-foreground'"
            data-view-mode="users"
            @click="viewMode = 'users'"
          >
            <Users class="h-3.5 w-3.5" />
            <span>{{ t('按用户', 'By user') }}</span>
          </button>
          <button
            type="button"
            class="inline-flex items-center gap-1.5 rounded-md px-3 py-1 text-xs font-medium transition-colors"
            :class="viewMode === 'groups'
              ? 'bg-background text-foreground shadow-xs'
              : 'text-muted-foreground hover:text-foreground'"
            data-view-mode="groups"
            @click="viewMode = 'groups'"
          >
            <FolderKanban class="h-3.5 w-3.5" />
            <span>{{ t('按用户组', 'By group') }}</span>
          </button>
        </div>
      </template>

      <template #range-picker>
        <TimeRangePicker
          :model-value="{ ...range, preset: relativePreset || undefined }"
          :preset-options="['last1hour', 'today', 'yesterday', 'last24hours', 'last7days', 'last30days', 'last90days', 'custom']"
          :show-granularity="false"
          @update:model-value="handleRangePicker"
        />
      </template>

      <div
        ref="exportMenuRef"
        class="relative"
      >
        <Button
          type="button"
          variant="outline"
          size="sm"
          :disabled="exporting"
          :aria-expanded="exportMenuOpen"
          aria-haspopup="menu"
          @click="exportMenuOpen = !exportMenuOpen"
        >
          <Download class="mr-1.5 h-4 w-4" />
          <span>{{ t('导出报表', 'Export') }}</span>
          <ChevronDown class="ml-1 h-3.5 w-3.5 text-muted-foreground" />
        </Button>
        <div
          v-if="exportMenuOpen"
          role="menu"
          class="absolute right-0 z-30 mt-1.5 w-48 rounded-xl border bg-popover p-1 text-popover-foreground shadow-md"
        >
          <button
            type="button"
            role="menuitem"
            class="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs transition-colors hover:bg-muted"
            @click="handleExport('users')"
          >
            <FileSpreadsheet class="h-3.5 w-3.5 text-muted-foreground" />
            <span>{{ t('导出用户报表', 'Export user report') }}</span>
          </button>
          <button
            type="button"
            role="menuitem"
            class="flex w-full items-center gap-2 rounded-lg px-2.5 py-2 text-left text-xs transition-colors hover:bg-muted"
            @click="handleExport('models')"
          >
            <FileBarChart2 class="h-3.5 w-3.5 text-muted-foreground" />
            <span>{{ t('导出模型报表', 'Export model report') }}</span>
          </button>
        </div>
      </div>
    </OverviewToolbar>

    <OverviewStatus
      :error="error || exportError"
      @retry="refreshAll"
    />

    <template v-if="viewMode === 'users'">
      <UserFinanceSummary
        :summary="data?.data.summary"
        :finance="data?.data.finance_summary"
        :user-count="data?.data.summary?.user_count"
        :active-user-count="data?.data.summary?.active_user_count"
      />

      <div
        v-if="hasActiveUserFilter"
        class="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-primary/25 bg-primary/5 px-4 py-2.5 text-xs"
        data-active-filter-banner
      >
        <div class="flex flex-wrap items-center gap-2 text-foreground">
          <Filter class="h-3.5 w-3.5 text-primary" />
          <span>{{ t('上方汇总与账目仅包含匹配的用户', 'The summary and accounts include matching users only') }}</span>
          <span
            v-if="query.search"
            class="rounded-full bg-background px-2 py-0.5 text-[11px] font-medium text-muted-foreground"
          >
            {{ t('关键词', 'Search') }}: {{ query.search }}
          </span>
          <span
            v-if="activeFilterLabel"
            class="rounded-full bg-background px-2 py-0.5 text-[11px] font-medium text-muted-foreground"
          >
            {{ activeFilterLabel }}
          </span>
        </div>
        <button
          type="button"
          class="font-medium text-primary hover:underline"
          @click="clearAllFilters"
        >
          {{ t('清除筛选', 'Clear filters') }}
        </button>
      </div>

      <UserReports
        :revision="revision"
        hide-export
      />

      <UserComparePanel
        :users="compareUsers"
        :range="range"
        :revision="revision"
        @remove="removeCompareUser"
        @clear="compareUsers = []"
      />

      <TableCard
        :title="t('用户排行与账目', 'User rankings and accounts')"
        :description="t('点击用户查看分析抽屉；消费与到账按所选时间统计，余额为当前值', 'Click a user for full analysis; consumption and credits follow the selected period, balances are current')"
        class="relative min-w-0"
        data-user-accounts
      >
        <template #actions>
          <div class="flex w-full flex-col gap-2 sm:flex-row sm:flex-wrap sm:items-center sm:justify-end md:w-auto">
            <div
              class="inline-flex flex-wrap items-center gap-1 rounded-lg border border-border/70 bg-muted/40 p-0.5"
              role="group"
              :aria-label="t('快速筛选', 'Quick filters')"
              data-user-filters
            >
              <button
                v-for="pill in filterPills"
                :key="pill.key"
                type="button"
                class="rounded-md px-2.5 py-1 text-xs font-medium transition-colors"
                :class="activeFilterKey === pill.key
                  ? 'bg-background text-foreground shadow-xs'
                  : 'text-muted-foreground hover:text-foreground'"
                :data-user-filter="pill.key"
                @click="applyFilter(pill.key)"
              >
                {{ pill.label }}
              </button>
            </div>
            <form
              class="flex w-full items-center gap-1.5 sm:w-auto"
              @submit.prevent="submitSearch"
            >
              <div class="relative min-w-0 flex-1 sm:w-48 sm:flex-none">
                <Search class="pointer-events-none absolute left-2.5 top-1/2 z-10 h-3.5 w-3.5 -translate-y-1/2 text-muted-foreground" />
                <Input
                  v-model="search"
                  type="search"
                  :placeholder="t('搜索用户名 / 邮箱', 'Search user / email')"
                  :aria-label="t('搜索用户', 'Search users')"
                  class="h-8 w-full border-border/60 pl-8 text-xs"
                />
              </div>
              <Button
                type="submit"
                size="sm"
                variant="outline"
                class="h-8 text-xs"
              >
                {{ t('查询', 'Search') }}
              </Button>
            </form>
          </div>
        </template>

        <div
          class="hidden min-w-0 overflow-x-auto md:block"
          :aria-busy="loading"
        >
          <Table>
            <TableHeader>
              <TableRow class="border-b border-border/60 hover:bg-transparent">
                <TableHead class="h-11 w-14 font-semibold">
                  {{ t('序号', 'No.') }}
                </TableHead>
                <TableHead class="h-11 min-w-[180px] font-semibold">
                  {{ t('用户', 'User') }}
                </TableHead>
                <SortableTableHead
                  v-for="column in sortableMetricColumns"
                  :key="column.key"
                  class="h-11 text-right font-semibold"
                  :column-key="column.key"
                  :active-key="requestQuery.sort"
                  :direction="requestQuery.order"
                  default-direction="desc"
                  align="right"
                  @sort="sort"
                >
                  {{ column.label }}
                </SortableTableHead>
                <TableHead class="h-11 text-right font-semibold">
                  {{ t('充值', 'Recharges') }}
                </TableHead>
                <TableHead class="h-11 text-right font-semibold">
                  {{ t('余额', 'Balance') }}
                </TableHead>
                <SortableTableHead
                  class="h-11 text-right font-semibold"
                  column-key="last_used_at"
                  :active-key="requestQuery.sort"
                  :direction="requestQuery.order"
                  default-direction="desc"
                  align="right"
                  @sort="sort"
                >
                  {{ t('最近使用', 'Last used') }}
                </SortableTableHead>
                <TableHead class="h-11 w-28 text-right font-semibold">
                  {{ t('操作', 'Actions') }}
                </TableHead>
              </TableRow>
            </TableHeader>
            <TableBody>
              <TableRow
                v-for="(user, index) in usersList"
                :key="user.user_id"
                class="h-[68px] border-b border-border/40 transition-colors hover:bg-muted/30"
              >
                <TableCell
                  class="py-3 text-xs font-medium text-muted-foreground tabular-nums"
                  data-user-rank
                >
                  {{ (data?.data.offset ?? requestQuery.offset) + index + 1 }}
                </TableCell>
                <TableCell class="max-w-60 py-3 text-xs">
                  <div class="flex items-center gap-2.5">
                    <span
                      class="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-[11px] font-semibold uppercase"
                      :class="user.is_active ? 'bg-primary/10 text-primary' : 'bg-muted text-muted-foreground'"
                    >
                      {{ userInitial(user.username) }}
                    </span>
                    <div class="min-w-0">
                      <div class="flex items-center gap-1.5">
                        <button
                          type="button"
                          class="truncate font-medium text-foreground hover:text-primary hover:underline"
                          @click="openDrawer(user, 'overview')"
                        >
                          {{ user.username }}
                        </button>
                        <span
                          v-if="!user.is_active"
                          class="shrink-0 rounded-full bg-muted px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground"
                        >
                          {{ t('停用', 'Disabled') }}
                        </span>
                      </div>
                      <p
                        v-if="user.email"
                        class="mt-0.5 truncate text-[11px] text-muted-foreground"
                        :title="user.email"
                      >
                        {{ user.email }}
                      </p>
                    </div>
                  </div>
                </TableCell>
                <TableCell
                  class="whitespace-nowrap py-3 text-right text-xs tabular-nums"
                  :title="user.billable_amount?.value ?? ''"
                >
                  <div class="inline-flex flex-col items-end gap-1">
                    <span class="font-semibold text-foreground">{{ money(user.billable_amount) }}</span>
                    <div
                      v-if="maxBillable > 0"
                      class="h-1 w-16 overflow-hidden rounded-full bg-muted"
                    >
                      <div
                        class="h-full rounded-full bg-primary/75"
                        :style="{ width: `${billableShare(user.billable_amount?.value)}%` }"
                      />
                    </div>
                  </div>
                </TableCell>
                <TableCell class="whitespace-nowrap py-3 text-right text-xs tabular-nums">
                  {{ count(user.request_count) }}
                </TableCell>
                <TableCell class="whitespace-nowrap py-3 text-right text-xs tabular-nums">
                  {{ count(user.total_tokens) }}
                </TableCell>
                <TableCell class="whitespace-nowrap py-3 text-right text-xs tabular-nums">
                  {{ money(user.finance?.recharge_amount) }}
                </TableCell>
                <TableCell class="whitespace-nowrap py-3 text-right text-xs font-medium tabular-nums">
                  {{ money(user.finance?.wallet_balance) }}
                </TableCell>
                <TableCell class="whitespace-nowrap py-3 text-right text-xs text-muted-foreground">
                  <div>{{ timestamp(user.last_used_at, range.timezone) }}</div>
                  <div
                    v-if="user.active_days > 0"
                    class="mt-0.5 text-[11px] tabular-nums text-muted-foreground/80"
                  >
                    {{ t(`${user.active_days} 天活跃`, `${user.active_days}d active`) }}
                  </div>
                </TableCell>
                <TableCell class="whitespace-nowrap py-3 text-right text-xs">
                  <div class="inline-flex items-center justify-end gap-0.5">
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      class="h-8 w-8"
                      :title="`${t('查看', 'View')} ${user.username} ${t('使用趋势', 'usage trend')}`"
                      :aria-label="`${t('查看', 'View')} ${user.username} ${t('使用趋势', 'usage trend')}`"
                      @click="openDrawer(user, 'overview')"
                    >
                      <ChartNoAxesCombined class="h-4 w-4" />
                    </Button>
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      class="h-8 w-8"
                      :title="`${t('查看', 'View')} ${user.username} ${t('账目', 'account')}`"
                      :aria-label="`${t('查看', 'View')} ${user.username} ${t('账目', 'account')}`"
                      @click="openDrawer(user, 'wallet')"
                    >
                      <ReceiptText class="h-4 w-4" />
                    </Button>
                    <Button
                      type="button"
                      variant="ghost"
                      size="icon"
                      class="h-8 w-8"
                      :class="isCompared(user.user_id) ? 'bg-primary/10 text-primary hover:bg-primary/15' : ''"
                      :disabled="!isCompared(user.user_id) && compareUsers.length >= 4"
                      :title="isCompared(user.user_id)
                        ? `${t('取消对比', 'Remove from comparison')} ${user.username}`
                        : `${t('加入对比', 'Compare')} ${user.username}`"
                      :aria-label="isCompared(user.user_id)
                        ? `${t('取消对比', 'Remove from comparison')} ${user.username}`
                        : `${t('加入对比', 'Compare')} ${user.username}`"
                      :aria-pressed="isCompared(user.user_id)"
                      @click="toggleCompare(user)"
                    >
                      <GitCompareArrows class="h-4 w-4" />
                    </Button>
                  </div>
                </TableCell>
              </TableRow>
              <TableRow v-if="!usersList.length">
                <TableCell
                  colspan="9"
                  class="py-12 text-center text-muted-foreground"
                >
                  {{ loading ? t('加载中', 'Loading') : error ? t('用户账目暂不可用', 'User accounts unavailable') : t('没有符合条件的用户', 'No matching users') }}
                </TableCell>
              </TableRow>
            </TableBody>
          </Table>
        </div>

        <div
          class="divide-y divide-border/50 md:hidden"
          :aria-busy="loading"
        >
          <div
            v-for="(user, index) in usersList"
            :key="`mobile-${user.user_id}`"
            class="space-y-3 p-4"
          >
            <div class="flex items-start justify-between gap-2">
              <div class="flex min-w-0 items-center gap-2.5">
                <span class="text-xs font-medium text-muted-foreground tabular-nums">
                  #{{ (data?.data.offset ?? requestQuery.offset) + index + 1 }}
                </span>
                <div class="min-w-0">
                  <div class="flex items-center gap-1.5">
                    <button
                      type="button"
                      class="truncate text-sm font-medium text-foreground hover:text-primary hover:underline"
                      @click="openDrawer(user, 'overview')"
                    >
                      {{ user.username }}
                    </button>
                    <span
                      v-if="!user.is_active"
                      class="rounded-full bg-muted px-1.5 py-0.5 text-[10px] font-medium text-muted-foreground"
                    >
                      {{ t('停用', 'Disabled') }}
                    </span>
                  </div>
                  <p
                    v-if="user.email"
                    class="truncate text-xs text-muted-foreground"
                  >
                    {{ user.email }}
                  </p>
                </div>
              </div>
              <div class="flex shrink-0 items-center gap-1">
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  class="h-8 w-8"
                  :aria-label="`${t('查看', 'View')} ${user.username} ${t('使用趋势', 'usage trend')}`"
                  @click="openDrawer(user, 'overview')"
                >
                  <ChartNoAxesCombined class="h-4 w-4" />
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  class="h-8 w-8"
                  :aria-label="`${t('查看', 'View')} ${user.username} ${t('账目', 'account')}`"
                  @click="openDrawer(user, 'wallet')"
                >
                  <ReceiptText class="h-4 w-4" />
                </Button>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon"
                  class="h-8 w-8"
                  :class="isCompared(user.user_id) ? 'bg-primary/10 text-primary' : ''"
                  :disabled="!isCompared(user.user_id) && compareUsers.length >= 4"
                  :aria-label="`${t('加入对比', 'Compare')} ${user.username}`"
                  @click="toggleCompare(user)"
                >
                  <GitCompareArrows class="h-4 w-4" />
                </Button>
              </div>
            </div>
            <dl class="grid grid-cols-2 gap-2 rounded-xl bg-muted/30 p-3 text-xs tabular-nums">
              <div>
                <dt class="text-[11px] text-muted-foreground">
                  {{ t('消费', 'Consumption') }}
                </dt>
                <dd class="mt-0.5 font-semibold">
                  {{ money(user.billable_amount) }}
                </dd>
              </div>
              <div>
                <dt class="text-[11px] text-muted-foreground">
                  {{ t('余额', 'Balance') }}
                </dt>
                <dd class="mt-0.5 font-medium">
                  {{ money(user.finance?.wallet_balance) }}
                </dd>
              </div>
              <div>
                <dt class="text-[11px] text-muted-foreground">
                  {{ t('请求 / Tokens', 'Requests / Tokens') }}
                </dt>
                <dd class="mt-0.5">
                  {{ count(user.request_count) }} / {{ count(user.total_tokens) }}
                </dd>
              </div>
              <div>
                <dt class="text-[11px] text-muted-foreground">
                  {{ t('最近使用', 'Last used') }}
                </dt>
                <dd class="mt-0.5 text-muted-foreground">
                  {{ timestamp(user.last_used_at, range.timezone) }}
                </dd>
              </div>
            </dl>
          </div>
          <div
            v-if="!usersList.length"
            class="py-12 text-center text-sm text-muted-foreground"
          >
            {{ loading ? t('加载中', 'Loading') : error ? t('用户账目暂不可用', 'User accounts unavailable') : t('没有符合条件的用户', 'No matching users') }}
          </div>
        </div>

        <template #pagination>
          <Pagination
            v-if="data"
            :total="data.data.total"
            :current="Math.floor(requestQuery.offset / requestQuery.limit) + 1"
            :page-size="requestQuery.limit"
            :page-size-options="[25, 50, 100]"
            @update:current="changePage"
            @update:page-size="changePageSize"
          />
        </template>
      </TableCard>
    </template>

    <UserUsageStats
      v-else
      :range="range"
      :revision="revision"
      locked-scope="user_group"
      @select-user="user => openDrawer(user, 'overview')"
    />

    <UserAccountDrawer
      v-if="drawerUser"
      :key="drawerUser.user_id"
      :user="drawerUser"
      :timezone="range.timezone"
      :initial-tab="drawerTab"
      @close="drawerUser = null"
    />
  </main>
</template>

<script setup lang="ts">
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import {
  ChartNoAxesCombined,
  ChevronDown,
  Download,
  FileBarChart2,
  FileSpreadsheet,
  Filter,
  FolderKanban,
  GitCompareArrows,
  ReceiptText,
  Search,
  Users,
} from 'lucide-vue-next'
import {
  Button,
  Input,
  Pagination,
  SortableTableHead,
  Table,
  TableBody,
  TableCard,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui'
import TimeRangePicker from '@/components/common/TimeRangePicker.vue'
import type { DateRangeParams } from '@/features/usage/types'
import { overviewApi } from '@/api/overview'
import OverviewToolbar from '@/features/overview/components/OverviewToolbar.vue'
import OverviewStatus from '@/features/overview/components/OverviewStatus.vue'
import UserFinanceSummary from '@/features/overview/users/UserFinanceSummary.vue'
import UserReports from '@/features/overview/users/UserReports.vue'
import UserAccountDrawer, { type UserDrawerTab } from '@/features/overview/users/UserAccountDrawer.vue'
import UserComparePanel, { type CompareUser } from '@/features/overview/users/UserComparePanel.vue'
import UserUsageStats from '@/features/overview/users/UserUsageStats.vue'
import { useUserAnalysisRefresh } from '@/features/overview/users/useUserAnalysisRefresh'
import { presetRange, rangeFromQuery, useOverviewQuery } from '@/features/overview/query'
import { useOverviewRequest } from '@/features/overview/useOverviewRequest'
import { useOverviewExport } from '@/features/overview/useOverviewExport'
import { useOverviewI18n } from '@/features/overview/i18n'
import { count, money, timestamp } from '@/features/overview/format'

type QuickFilterKey = 'all' | 'used' | 'unused' | 'disabled'
type DrawerUser = { user_id: string; username: string; email?: string | null; is_active?: boolean }

const { t } = useOverviewI18n()
const { query, range, relativePreset, refreshRange, setRange, patch } = useOverviewQuery('today', { rolling: true })
const { revision, autoRefresh, refreshTitle, refreshAll, toggleAutoRefresh } = useUserAnalysisRefresh(refreshRange)

const viewMode = ref<'users' | 'groups'>('users')
const search = ref(query.value.search || '')
const drawerUser = ref<DrawerUser | null>(null)
const drawerTab = ref<UserDrawerTab>('overview')
const compareUsers = ref<CompareUser[]>([])
const paginationUpdating = ref(false)
const exportMenuOpen = ref(false)
const exportMenuRef = ref<HTMLElement | null>(null)

watch(() => query.value.search, value => { search.value = value || '' })

const allowedSorts = ['billable_amount', 'request_count', 'total_tokens', 'last_used_at']
const requestQuery = computed(() => ({
  ...range.value,
  ...(query.value.search ? { search: query.value.search } : {}),
  ...(query.value.account_status ? { account_status: query.value.account_status } : {}),
  ...(query.value.usage_status ? { usage_status: query.value.usage_status } : {}),
  limit: Math.max(1, Math.min(100, query.value.limit || 25)),
  offset: query.value.offset || 0,
  sort: allowedSorts.includes(query.value.sort || '') ? query.value.sort : 'billable_amount',
  order: query.value.order || 'desc',
}))

const modelExportQuery = computed(() => ({
  ...range.value,
  granularity: Date.parse(range.value.to) - Date.parse(range.value.from) <= 48 * 3_600_000 ? 'hour' as const : 'day' as const,
  group_by: 'model',
  sort: 'total_tokens',
  order: 'desc' as const,
}))

const scope = computed(() => JSON.stringify({
  ...requestQuery.value,
  ...(relativePreset.value ? { from: undefined, to: undefined, preset: relativePreset.value } : {}),
}))

const { data, loading, error } = useOverviewRequest(
  () => JSON.stringify([requestQuery.value, revision.value]),
  signal => overviewApi.users(requestQuery.value, signal),
  { scopeKey: scope, enabled: () => viewMode.value === 'users' },
)
const { exporting, exportError, exportCsv } = useOverviewExport()

const usersList = computed(() => data.value?.data.items || [])

const maxBillable = computed(() => usersList.value.reduce((max, item) => {
  const value = Number(item.billable_amount?.value)
  return Number.isFinite(value) && value > max ? value : max
}, 0))

function billableShare(raw: string | null | undefined): number {
  const value = Number(raw)
  if (!Number.isFinite(value) || value <= 0 || maxBillable.value <= 0) return 0
  return Math.max(4, Math.min(100, (value / maxBillable.value) * 100))
}

const sortableMetricColumns = computed(() => [
  { key: 'billable_amount', label: t('消费', 'Consumption') },
  { key: 'request_count', label: t('请求数', 'Requests') },
  { key: 'total_tokens', label: 'Tokens' },
])

const filterPills = computed<{ key: QuickFilterKey; label: string }[]>(() => [
  { key: 'all', label: t('全部', 'All') },
  { key: 'used', label: t('有使用', 'Active') },
  { key: 'unused', label: t('无使用', 'No usage') },
  { key: 'disabled', label: t('已停用', 'Disabled') },
])

const activeFilterKey = computed<QuickFilterKey>(() => {
  if (query.value.account_status === 'disabled' || query.value.account_status === 'inactive') return 'disabled'
  if (query.value.usage_status === 'used' || query.value.usage_status === 'active') return 'used'
  if (query.value.usage_status === 'unused' || query.value.usage_status === 'inactive') return 'unused'
  return 'all'
})

const hasActiveUserFilter = computed(() => Boolean(query.value.search) || activeFilterKey.value !== 'all')

const activeFilterLabel = computed(() => {
  if (activeFilterKey.value === 'all') return ''
  return filterPills.value.find(item => item.key === activeFilterKey.value)?.label || ''
})

function applyFilter(key: QuickFilterKey) {
  if (key === 'all') {
    void patch({ account_status: undefined, usage_status: undefined, offset: undefined })
    return
  }
  if (key === 'disabled') {
    void patch({ account_status: 'disabled', usage_status: undefined, offset: undefined })
    return
  }
  void patch({ account_status: undefined, usage_status: key, offset: undefined })
}

function submitSearch() {
  void patch({ search: search.value.trim() || undefined, offset: undefined })
}

function clearAllFilters() {
  search.value = ''
  void patch({ search: undefined, account_status: undefined, usage_status: undefined, offset: undefined })
}

function openDrawer(user: DrawerUser, tab: UserDrawerTab) {
  drawerTab.value = tab
  drawerUser.value = user
}

function isCompared(userId: string): boolean {
  return compareUsers.value.some(item => item.user_id === userId)
}

function toggleCompare(user: { user_id: string; username: string }) {
  if (isCompared(user.user_id)) {
    removeCompareUser(user.user_id)
    return
  }
  if (compareUsers.value.length >= 4) return
  compareUsers.value = [...compareUsers.value, { user_id: user.user_id, username: user.username }]
}

function removeCompareUser(userId: string) {
  compareUsers.value = compareUsers.value.filter(item => item.user_id !== userId)
}

function userInitial(name: string): string {
  const trimmed = name.trim()
  return trimmed ? trimmed.slice(0, 1) : '?'
}

function handleExport(kind: 'users' | 'models') {
  exportMenuOpen.value = false
  if (kind === 'users') {
    void exportCsv('users', requestQuery.value)
  } else {
    void exportCsv('breakdown', modelExportQuery.value)
  }
}

function onDocumentClick(event: MouseEvent) {
  if (!exportMenuOpen.value) return
  if (exportMenuRef.value && !exportMenuRef.value.contains(event.target as Node)) {
    exportMenuOpen.value = false
  }
}

function onKeydown(event: KeyboardEvent) {
  if (event.key === 'Escape') exportMenuOpen.value = false
}

onMounted(() => {
  document.addEventListener('click', onDocumentClick)
  document.addEventListener('keydown', onKeydown)
})

onUnmounted(() => {
  document.removeEventListener('click', onDocumentClick)
  document.removeEventListener('keydown', onKeydown)
})

function sameRange(left: DateRangeParams, right: typeof range.value): boolean {
  return left.from === right.from && left.to === right.to && (left.timezone || right.timezone) === right.timezone
}

function handleRangePicker(value: DateRangeParams) {
  const timezone = value.timezone || range.value.timezone
  if (value.preset) {
    if (value.preset === relativePreset.value) return
    const next = value.preset === 'yesterday'
      ? rangeFromQuery({ preset: value.preset, timezone }, range.value)
      : presetRange(value.preset, timezone)
    void setRange(next, value.preset)
    return
  }
  if (value.from && value.to) {
    if (sameRange(value, range.value)) return
    void setRange({ from: value.from, to: value.to, timezone }, undefined)
    return
  }
  if (value.start_date && value.end_date) {
    const next = rangeFromQuery({ start_date: value.start_date, end_date: value.end_date, timezone }, range.value)
    if (!sameRange(next, range.value)) void setRange(next)
  }
}

function sort({ key, direction }: { key: string; direction: 'asc' | 'desc' }) {
  void patch({ sort: key, order: direction, offset: undefined })
}

async function changePage(page: number) {
  if (loading.value || paginationUpdating.value) return
  paginationUpdating.value = true
  try {
    await patch({ offset: (page - 1) * requestQuery.value.limit })
  } finally {
    paginationUpdating.value = false
  }
}

async function changePageSize(size: number) {
  if (loading.value || paginationUpdating.value) return
  paginationUpdating.value = true
  try {
    await patch({ limit: size, offset: 0 })
  } finally {
    paginationUpdating.value = false
  }
}
</script>
