<template>
  <div class="space-y-4">
    <!-- 主视图：全宽兑换码批次列表 -->
    <div class="rounded-2xl border border-border/60 overflow-hidden bg-background">
      <div class="flex flex-wrap items-center justify-between gap-3 border-b border-border/50 px-5 py-3.5">
        <div class="flex flex-wrap items-center gap-3">
          <div class="flex items-center gap-2">
            <h4 class="text-sm font-semibold text-foreground">
              {{ t('wallet.redeem.batchesTitle') }}
            </h4>
            <span class="rounded-full bg-muted px-2 py-0.5 text-[11px] font-medium text-muted-foreground tabular-nums">
              {{ t('ui.total76e547a') }} {{ redeemBatchTotal }} {{ t('ui.batches') }}
            </span>
          </div>

          <div
            class="inline-flex items-center rounded-lg border border-border/70 bg-muted/40 p-0.5"
            role="tablist"
            :aria-label="t('wallet.redeem.batchStatusFilter')"
          >
            <button
              v-for="option in batchStatusOptions"
              :key="option.value"
              type="button"
              role="tab"
              :aria-selected="redeemBatchStatusFilter === option.value"
              class="rounded-md px-2.5 py-1 text-xs font-medium transition-colors"
              :class="redeemBatchStatusFilter === option.value ? 'redeem-filter-pill--active' : 'text-muted-foreground hover:text-foreground'"
              @click="redeemBatchStatusFilter = option.value"
            >
              {{ option.label }}
            </button>
          </div>
        </div>

        <div class="flex items-center gap-2">
          <RefreshButton
            :loading="loadingRedeemBatches || loadingRedeemCodes"
            @click="() => loadBatches()"
          />
          <Button
            size="sm"
            data-testid="open-create-redeem-dialog"
            @click="openCreateDialog"
          >
            <Plus class="mr-1.5 h-3.5 w-3.5" />
            {{ t('ui.generateRedemptionCodes') }}
          </Button>
        </div>
      </div>

      <div class="overflow-x-auto">
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead>{{ t('ui.batch') }}</TableHead>
              <TableHead class="whitespace-nowrap">
                {{ t('wallet.redeem.creditType') }}
              </TableHead>
              <TableHead class="whitespace-nowrap">
                {{ t('ui.faceValue') }}
              </TableHead>
              <TableHead class="whitespace-nowrap">
                {{ t('wallet.redeem.usageProgress') }}
              </TableHead>
              <TableHead class="whitespace-nowrap">
                {{ t('ui.status6320b4a') }}
              </TableHead>
              <TableHead class="whitespace-nowrap">
                {{ t('wallet.redeem.validityPeriod') }}
              </TableHead>
              <TableHead class="text-right whitespace-nowrap">
                {{ t('ui.actionsed31fbb') }}
              </TableHead>
            </TableRow>
          </TableHeader>
          <TableBody>
            <TableRow
              v-for="batch in redeemBatches"
              :key="batch.id"
              class="transition-colors hover:bg-muted/25"
              :class="detailDrawerOpen && batch.id === selectedRedeemBatchId ? 'redeem-batch-row--active' : ''"
            >
              <TableCell class="min-w-[180px] max-w-[260px]">
                <div
                  v-if="inlineEdit.batchId === batch.id && inlineEdit.field === 'name'"
                  class="flex items-center gap-1"
                >
                  <input
                    v-model="inlineEdit.value"
                    type="text"
                    maxlength="120"
                    :disabled="inlineEdit.saving || inlineEdit.confirming"
                    data-testid="inline-edit-input"
                    :aria-label="t('wallet.redeem.editBatchName')"
                    class="h-7 min-w-0 flex-1 rounded-md border border-primary bg-background px-2 text-sm text-foreground outline-none disabled:opacity-60"
                    @keydown.enter.prevent="saveInlineEdit(batch)"
                    @keydown.esc.stop="cancelInlineEdit"
                    @blur="handleInlineEditBlur"
                  >
                  <button
                    type="button"
                    :disabled="inlineEdit.saving || inlineEdit.confirming"
                    data-testid="inline-edit-confirm"
                    :title="t('wallet.redeem.saveShortcut')"
                    class="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-border bg-background text-emerald-600 transition-colors hover:bg-muted disabled:opacity-50"
                    @mousedown.prevent
                    @click="saveInlineEdit(batch)"
                  >
                    <Check class="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    :disabled="inlineEdit.saving || inlineEdit.confirming"
                    data-testid="inline-edit-cancel"
                    :title="t('wallet.redeem.cancelShortcut')"
                    class="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-border bg-background text-muted-foreground transition-colors hover:bg-muted hover:text-foreground disabled:opacity-50"
                    @mousedown.prevent
                    @click="cancelInlineEdit"
                  >
                    <X class="h-3.5 w-3.5" />
                  </button>
                </div>
                <div
                  v-else
                  class="inline-block max-w-full cursor-text truncate rounded px-1 -mx-1 text-sm font-medium text-foreground transition-colors hover:bg-muted/70"
                  :data-testid="`batch-name-cell-${batch.id}`"
                  :title="`${batch.name}（双击修改名称）`"
                  @dblclick="startInlineEdit(batch, 'name')"
                >
                  {{ batch.name }}
                </div>
                <div
                  v-if="batch.description"
                  class="mt-0.5 truncate text-xs text-muted-foreground"
                  :title="batch.description"
                >
                  {{ batch.description }}
                </div>
              </TableCell>

              <TableCell class="whitespace-nowrap">
                <div
                  class="inline-flex items-center rounded-lg border border-border/70 bg-muted/40 p-0.5"
                  role="radiogroup"
                  :aria-label="`${batch.name} 入账类型`"
                  :data-testid="`batch-bucket-switch-${batch.id}`"
                >
                  <button
                    type="button"
                    role="radio"
                    :aria-checked="batch.balance_bucket === 'recharge'"
                    :disabled="isBucketSwitchDisabled(batch)"
                    :data-testid="`batch-bucket-recharge-${batch.id}`"
                    :title="bucketSwitchTitle(batch, 'recharge')"
                    class="rounded-md px-2.5 py-1 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-60"
                    :class="batch.balance_bucket === 'recharge' ? 'redeem-bucket-option--recharge' : 'text-muted-foreground hover:text-foreground'"
                    @click="updateBatchBucket(batch, 'recharge')"
                  >
                    {{ t('wallet.redeem.bucketRecharge') }}
                  </button>
                  <button
                    type="button"
                    role="radio"
                    :aria-checked="batch.balance_bucket !== 'recharge'"
                    :disabled="isBucketSwitchDisabled(batch)"
                    :data-testid="`batch-bucket-gift-${batch.id}`"
                    :title="bucketSwitchTitle(batch, 'gift')"
                    class="rounded-md px-2.5 py-1 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-60"
                    :class="batch.balance_bucket !== 'recharge' ? 'redeem-bucket-option--gift' : 'text-muted-foreground hover:text-foreground'"
                    @click="updateBatchBucket(batch, 'gift')"
                  >
                    {{ t('wallet.redeem.bucketGift') }}
                  </button>
                </div>
              </TableCell>

              <TableCell class="tabular-nums font-semibold whitespace-nowrap">
                <div
                  v-if="inlineEdit.batchId === batch.id && inlineEdit.field === 'amount'"
                  class="flex items-center gap-1"
                >
                  <span class="text-xs font-medium text-muted-foreground">$</span>
                  <input
                    v-model="inlineEdit.value"
                    type="number"
                    min="0.01"
                    step="0.01"
                    :disabled="inlineEdit.saving || inlineEdit.confirming"
                    data-testid="inline-edit-input"
                    :aria-label="t('wallet.redeem.editFaceValue')"
                    class="h-7 w-24 rounded-md border border-primary bg-background px-2 text-sm font-semibold tabular-nums text-foreground outline-none disabled:opacity-60"
                    @keydown.enter.prevent="saveInlineEdit(batch)"
                    @keydown.esc.stop="cancelInlineEdit"
                    @blur="handleInlineEditBlur"
                  >
                  <button
                    type="button"
                    :disabled="inlineEdit.saving || inlineEdit.confirming"
                    data-testid="inline-edit-confirm"
                    :title="t('wallet.redeem.saveShortcut')"
                    class="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-border bg-background text-emerald-600 transition-colors hover:bg-muted disabled:opacity-50"
                    @mousedown.prevent
                    @click="saveInlineEdit(batch)"
                  >
                    <Check class="h-3.5 w-3.5" />
                  </button>
                  <button
                    type="button"
                    :disabled="inlineEdit.saving || inlineEdit.confirming"
                    data-testid="inline-edit-cancel"
                    :title="t('wallet.redeem.cancelShortcut')"
                    class="inline-flex h-7 w-7 shrink-0 items-center justify-center rounded-md border border-border bg-background text-muted-foreground transition-colors hover:bg-muted hover:text-foreground disabled:opacity-50"
                    @mousedown.prevent
                    @click="cancelInlineEdit"
                  >
                    <X class="h-3.5 w-3.5" />
                  </button>
                </div>
                <span
                  v-else
                  class="inline-block rounded px-1 -mx-1 transition-colors"
                  :class="canEditBatchAmount(batch) ? 'cursor-text hover:bg-muted/70' : ''"
                  :data-testid="`batch-amount-cell-${batch.id}`"
                  :title="amountEditTitle(batch)"
                  @dblclick="startInlineEdit(batch, 'amount')"
                >
                  {{ formatCurrency(batch.amount_usd) }}
                </span>
              </TableCell>

              <TableCell class="whitespace-nowrap">
                <div class="flex items-center gap-2.5">
                  <div class="h-1.5 w-16 overflow-hidden rounded-full bg-muted">
                    <div
                      class="h-full rounded-full bg-primary transition-all"
                      :style="{ width: `${usagePercent(batch)}%` }"
                    />
                  </div>
                  <span class="text-xs text-muted-foreground tabular-nums">
                    {{ batch.redeemed_count }} / {{ batch.total_count }}
                  </span>
                </div>
              </TableCell>

              <TableCell class="whitespace-nowrap">
                <Badge :variant="batch.status === 'active' ? 'success' : 'secondary'">
                  {{ batch.status === 'active' ? t('ui.available4d99c97') : t('ui.disableda8c3698') }}
                </Badge>
              </TableCell>

              <TableCell class="whitespace-nowrap">
                <div class="text-xs text-foreground">
                  {{ batch.expires_at ? formatDateTime(batch.expires_at) : '永久有效' }}
                </div>
                <div
                  v-if="batch.created_at"
                  class="mt-0.5 text-[11px] text-muted-foreground"
                >
                  {{ t('wallet.redeem.createdAt') }} {{ formatDateTime(batch.created_at) }}
                </div>
              </TableCell>

              <TableCell class="text-right whitespace-nowrap">
                <div class="flex items-center justify-end gap-1.5">
                  <Button
                    size="sm"
                    variant="outline"
                    class="h-8 px-2.5 text-xs"
                    :data-testid="`batch-copy-codes-${batch.id}`"
                    :disabled="!hasPlainCodesForBatch(batch.id)"
                    :title="batchCopyButtonTitle(batch.id)"
                    @click="copyLatestBatchCodes(batch)"
                  >
                    <Check
                      v-if="copiedBatchId === batch.id"
                      class="mr-1 h-3.5 w-3.5 text-emerald-600"
                    />
                    <Copy
                      v-else
                      class="mr-1 h-3.5 w-3.5"
                    />
                    {{ batchCopyButtonLabel(batch.id) }}
                  </Button>
                  <Button
                    v-if="hasPlainCodesForBatch(batch.id)"
                    size="sm"
                    variant="outline"
                    class="h-8 px-2.5 text-xs"
                    :data-testid="`batch-export-codes-${batch.id}`"
                    :title="t('wallet.redeem.exportSessionCsvTitle')"
                    @click="exportBatchCsv(batch)"
                  >
                    <Download class="mr-1 h-3.5 w-3.5" />
                    {{ t('wallet.redeem.export') }}
                  </Button>
                  <Button
                    v-if="batch.status === 'active'"
                    size="sm"
                    variant="outline"
                    class="h-8 px-2.5 text-xs"
                    :data-testid="`batch-append-codes-${batch.id}`"
                    :disabled="isBatchAppendDisabled(batch)"
                    :title="batchAppendTitle(batch)"
                    @click="openAppendDialog(batch)"
                  >
                    <Plus class="mr-1 h-3.5 w-3.5" />
                    {{ t('wallet.redeem.addCodes') }}
                  </Button>
                  <Button
                    size="sm"
                    variant="outline"
                    class="h-8 px-2.5 text-xs"
                    :data-testid="`batch-view-codes-${batch.id}`"
                    @click="openBatchDetailDrawer(batch)"
                  >
                    {{ t('ui.viewCodes') }}
                  </Button>
                  <Button
                    v-if="batch.status === 'active'"
                    size="sm"
                    class="h-8 px-2.5 text-xs"
                    variant="destructive"
                    :disabled="Boolean(updatingBucketBatchIds[batch.id])"
                    :data-testid="`batch-disable-${batch.id}`"
                    @click="disableRedeemBatch(batch.id)"
                  >
                    {{ t('ui.disableBatch') }}
                  </Button>
                  <Button
                    v-if="batch.status === 'disabled'"
                    size="sm"
                    class="h-8 px-2.5 text-xs"
                    variant="destructive"
                    @click="deleteRedeemBatch(batch)"
                  >
                    {{ t('ui.deleteBatch') }}
                  </Button>
                </div>
              </TableCell>
            </TableRow>
            <TableRow v-if="!loadingRedeemBatches && redeemBatches.length === 0">
              <TableCell
                colspan="7"
                class="py-12"
              >
                <EmptyState
                  :title="t('ui.noRedemptionCodeBatches')"
                  :description="t('ui.createdBatchesWillAppearHere')"
                />
              </TableCell>
            </TableRow>
          </TableBody>
        </Table>
      </div>
    </div>

    <Pagination
      :current="redeemBatchPage"
      :total="redeemBatchTotal"
      :page-size="redeemBatchPageSize"
      @update:current="handleRedeemBatchPageChange"
      @update:page-size="handleRedeemBatchPageSizeChange"
    />

    <!-- 生成兑换码弹窗（舒适宽度，避免输入框过长） -->
    <Dialog
      v-model:open="createDialogOpen"
      size="lg"
      :title="t('ui.generateRedemptionCodesInBulk')"
      :description="t('ui.newlyGeneratedCodesCanBeRevealedDuringThisSessionAfter')"
    >
      <div class="space-y-4 py-1">
        <div class="space-y-1.5">
          <Label for="redeem-batch-name">{{ t('ui.batchName') }}</Label>
          <Input
            id="redeem-batch-name"
            v-model="redeemBatchForm.name"
            :placeholder="t('wallet.redeem.batchNamePlaceholder')"
            autocomplete="off"
          />
        </div>

        <div class="space-y-1.5">
          <Label>{{ t('wallet.redeem.creditType') }}</Label>
          <div
            class="grid grid-cols-2 gap-2.5"
            role="radiogroup"
            :aria-label="t('wallet.redeem.creditType')"
            data-testid="redeem-form-bucket-switch"
          >
            <button
              type="button"
              role="radio"
              :aria-checked="redeemBatchForm.balance_bucket === 'recharge'"
              data-testid="redeem-form-bucket-recharge"
              class="redeem-bucket-card rounded-xl border p-3 text-left transition-colors"
              :class="redeemBatchForm.balance_bucket === 'recharge' ? 'redeem-bucket-card--recharge' : 'border-border/70 bg-background hover:bg-muted/30'"
              @click="redeemBatchForm.balance_bucket = 'recharge'"
            >
              <div class="text-sm font-medium text-foreground">
                {{ t('wallet.redeem.rechargeBalance') }}
              </div>
              <div class="mt-0.5 text-xs text-muted-foreground">
                {{ t('wallet.redeem.rechargeBalanceHint') }}
              </div>
            </button>
            <button
              type="button"
              role="radio"
              :aria-checked="redeemBatchForm.balance_bucket === 'gift'"
              data-testid="redeem-form-bucket-gift"
              class="redeem-bucket-card rounded-xl border p-3 text-left transition-colors"
              :class="redeemBatchForm.balance_bucket === 'gift' ? 'redeem-bucket-card--gift' : 'border-border/70 bg-background hover:bg-muted/30'"
              @click="redeemBatchForm.balance_bucket = 'gift'"
            >
              <div class="text-sm font-medium text-foreground">
                {{ t('wallet.redeem.giftBalance') }}
              </div>
              <div class="mt-0.5 text-xs text-muted-foreground">
                {{ t('wallet.redeem.giftBalanceHint') }}
              </div>
            </button>
          </div>
        </div>

        <div class="grid grid-cols-2 gap-3">
          <div class="space-y-1.5">
            <Label for="redeem-batch-amount">{{ t('ui.faceValueUsd') }}</Label>
            <Input
              id="redeem-batch-amount"
              v-model.number="redeemBatchForm.amount_usd"
              type="number"
              min="0.01"
              step="0.01"
            />
          </div>
          <div class="space-y-1.5">
            <Label for="redeem-batch-count">{{ t('ui.numberToGenerate') }}</Label>
            <Input
              id="redeem-batch-count"
              v-model.number="redeemBatchForm.total_count"
              type="number"
              min="1"
              max="5000"
              step="1"
            />
          </div>
        </div>

        <div class="space-y-1.5">
          <Label for="redeem-batch-expires">{{ t('ui.expirationOptional') }}</Label>
          <Input
            id="redeem-batch-expires"
            v-model="redeemBatchForm.expires_at"
            type="datetime-local"
          />
        </div>

        <div class="space-y-1.5">
          <Label for="redeem-batch-desc">{{ t('ui.notesOptional') }}</Label>
          <Input
            id="redeem-batch-desc"
            v-model="redeemBatchForm.description"
            :placeholder="t('ui.forExampleHolidayCampaignOfflineChannelCommunityDistribution')"
            autocomplete="off"
          />
        </div>
      </div>

      <template #footer>
        <Button
          data-testid="redeem-generate-button"
          :disabled="submittingRedeemBatch"
          @click="submitRedeemCodeBatch"
        >
          {{ submittingRedeemBatch ? t('ui.generating') : t('ui.generateRedemptionCodes') }}
        </Button>
        <Button
          variant="outline"
          :disabled="submittingRedeemBatch"
          @click="createDialogOpen = false"
        >
          {{ t('common.cancel') }}
        </Button>
      </template>
    </Dialog>

    <!-- 兑换码明细侧边抽屉 -->
    <Dialog
      v-model:open="detailDrawerOpen"
      placement="right"
      size="3xl"
      no-padding
    >
      <template #header>
        <div class="shrink-0 border-b border-border px-5 py-4 space-y-3">
          <div class="flex items-start justify-between gap-3">
            <div class="min-w-0">
              <div class="flex flex-wrap items-center gap-2">
                <h3 class="truncate text-base font-semibold text-foreground">
                  {{ currentRedeemBatch?.name || t('ui.redemptionCodes59b83cf') }}
                </h3>
                <span
                  v-if="currentRedeemBatch"
                  class="inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium"
                  :class="currentRedeemBatch.balance_bucket === 'recharge' ? 'redeem-bucket-pill--recharge' : 'redeem-bucket-pill--gift'"
                >
                  {{ bucketLabel(currentRedeemBatch.balance_bucket) }}
                </span>
                <Badge
                  v-if="currentRedeemBatch"
                  :variant="currentRedeemBatch.status === 'active' ? 'success' : 'secondary'"
                >
                  {{ currentRedeemBatch.status === 'active' ? t('ui.available4d99c97') : t('ui.disableda8c3698') }}
                </Badge>
              </div>
              <p
                v-if="currentRedeemBatch"
                class="mt-1 text-xs text-muted-foreground tabular-nums"
              >
                {{ t('ui.faceValue') }} {{ formatCurrency(currentRedeemBatch.amount_usd) }} · {{ t('wallet.redeem.redeemed') }} {{ currentRedeemBatch.redeemed_count }} / {{ currentRedeemBatch.total_count }} · {{ t('wallet.redeem.remainingAvailable') }} {{ currentRedeemBatch.active_count }}
              </p>
            </div>
            <button
              type="button"
              class="inline-flex h-8 w-8 shrink-0 items-center justify-center rounded-lg text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
              :aria-label="t('wallet.redeem.close')"
              @click="detailDrawerOpen = false"
            >
              <X class="h-4 w-4" />
            </button>
          </div>

          <div class="flex flex-wrap items-center justify-between gap-2.5">
            <div
              class="inline-flex items-center rounded-lg border border-border/70 bg-muted/40 p-0.5"
              role="tablist"
              :aria-label="t('wallet.redeem.codeStatusFilter')"
            >
              <button
                v-for="option in codeStatusOptions"
                :key="option.value"
                type="button"
                role="tab"
                :aria-selected="redeemCodeStatusFilter === option.value"
                class="rounded-md px-2.5 py-1 text-xs font-medium transition-colors"
                :class="redeemCodeStatusFilter === option.value ? 'redeem-filter-pill--active' : 'text-muted-foreground hover:text-foreground'"
                @click="handleRedeemCodeStatusFilterChange(option.value)"
              >
                {{ option.label }}
              </button>
            </div>

            <div class="flex flex-wrap items-center gap-2">
              <Button
                v-if="currentRedeemBatch && currentRedeemBatch.status === 'active'"
                size="sm"
                variant="outline"
                class="h-8 px-2.5 text-xs"
                data-testid="detail-append-codes"
                :disabled="isBatchAppendDisabled(currentRedeemBatch)"
                :title="batchAppendTitle(currentRedeemBatch)"
                @click="openAppendDialog(currentRedeemBatch)"
              >
                <Plus class="mr-1 h-3.5 w-3.5" />
                {{ t('wallet.redeem.addCodes') }}
              </Button>
              <div class="flex items-center gap-1.5 text-xs text-muted-foreground">
                <span>{{ t('ui.revealCodes') }}</span>
                <Switch
                  :model-value="showPlainRedeemCodes"
                  :disabled="!canRevealPlainRedeemCodes"
                  @update:model-value="showPlainRedeemCodes = Boolean($event)"
                />
              </div>
              <Button
                v-if="currentRedeemBatch && hasLastAppendedCodes(currentRedeemBatch.id)"
                size="sm"
                class="h-8 px-2.5 text-xs"
                data-testid="detail-copy-latest-appended"
                @click="copyLastAppendedCodes(currentRedeemBatch)"
              >
                <Check
                  v-if="copiedLatestBatchId === currentRedeemBatch.id"
                  class="mr-1 h-3.5 w-3.5"
                />
                <Copy
                  v-else
                  class="mr-1 h-3.5 w-3.5"
                />
                {{ copiedLatestBatchId === currentRedeemBatch.id ? '已复制新增' : `复制本次新增 (${lastAppendedCodesByBatch[currentRedeemBatch.id]?.length || 0})` }}
              </Button>
              <Button
                v-if="currentRedeemBatch && canRevealPlainRedeemCodes && (!hasLastAppendedCodes(currentRedeemBatch.id) || hasSeparateLastAppendedCodes(currentRedeemBatch.id))"
                size="sm"
                variant="outline"
                class="h-8 px-2.5 text-xs"
                data-testid="detail-copy-all-codes"
                @click="copyBatchCodes(currentRedeemBatch)"
              >
                <Check
                  v-if="copiedAllBatchId === currentRedeemBatch.id"
                  class="mr-1 h-3.5 w-3.5 text-emerald-600"
                />
                <Copy
                  v-else
                  class="mr-1 h-3.5 w-3.5"
                />
                {{ copiedAllBatchId === currentRedeemBatch.id ? '已复制' : (hasSeparateLastAppendedCodes(currentRedeemBatch.id) ? `复制会话全部 (${currentBatchPlainCodes.length})` : '复制全部') }}
              </Button>
              <Button
                v-if="currentRedeemBatch && canRevealPlainRedeemCodes"
                size="sm"
                variant="outline"
                class="h-8 px-2.5 text-xs"
                :title="t('wallet.redeem.exportSessionCsvTitle')"
                @click="exportBatchCsv(currentRedeemBatch)"
              >
                <Download class="mr-1 h-3.5 w-3.5" />
                {{ t('wallet.redeem.exportSessionCsv') }}
              </Button>
            </div>
          </div>
        </div>
      </template>

      <div class="p-5 space-y-4">
        <div
          v-if="!canRevealPlainRedeemCodes"
          class="rounded-xl border border-border/60 bg-muted/25 px-3.5 py-2 text-xs text-muted-foreground"
        >
          {{ t('wallet.redeem.historicalBatchNotice') }}
        </div>

        <div class="rounded-xl border border-border/60 overflow-hidden bg-background">
          <div class="overflow-x-auto">
            <Table>
              <TableHeader>
                <TableRow>
                  <TableHead>{{ t('ui.redeemCodeabbb615') }}</TableHead>
                  <TableHead class="whitespace-nowrap">
                    {{ t('ui.status6320b4a') }}
                  </TableHead>
                  <TableHead class="whitespace-nowrap">
                    {{ t('ui.redeemedBy') }}
                  </TableHead>
                  <TableHead class="whitespace-nowrap">
                    {{ t('ui.linkedOrder0e96780') }}
                  </TableHead>
                  <TableHead class="text-right whitespace-nowrap">
                    {{ t('ui.actionsed31fbb') }}
                  </TableHead>
                </TableRow>
              </TableHeader>
              <TableBody>
                <TableRow
                  v-for="code in redeemCodes"
                  :key="code.id"
                >
                  <TableCell class="font-mono text-xs whitespace-nowrap">
                    <div class="inline-flex items-center gap-1.5">
                      <span>{{ displayRedeemCode(code) }}</span>
                      <span
                        v-if="isNewlyAppendedCode(code)"
                        class="rounded px-1.5 py-0.5 font-sans text-[10px] font-medium redeem-bucket-pill--recharge"
                      >
                        {{ t('wallet.redeem.newlyAddedBadge') }}
                      </span>
                      <button
                        v-if="showPlainRedeemCodes && plainCodeForRecord(code)"
                        type="button"
                        class="inline-flex h-5 w-5 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-muted hover:text-foreground"
                        :title="t('wallet.redeem.copySingleCode')"
                        @click="copySingleCode(code)"
                      >
                        <Copy class="h-3 w-3" />
                      </button>
                    </div>
                  </TableCell>
                  <TableCell class="whitespace-nowrap">
                    <Badge :variant="redeemCodeStatusBadge(code.status)">
                      {{ redeemCodeStatusLabel(code.status) }}
                    </Badge>
                  </TableCell>
                  <TableCell class="text-xs text-muted-foreground whitespace-nowrap">
                    {{ code.redeemed_by_user_name || code.redeemed_by_user_id || '-' }}
                  </TableCell>
                  <TableCell class="font-mono text-xs whitespace-nowrap">
                    {{ code.redeemed_order_no || code.redeemed_payment_order_id || '-' }}
                  </TableCell>
                  <TableCell class="text-right whitespace-nowrap">
                    <Button
                      v-if="code.status === 'active'"
                      size="sm"
                      variant="outline"
                      class="h-7 px-2 text-xs"
                      @click="disableRedeemCode(code.id)"
                    >
                      {{ t('ui.disable4e6fd0e') }}
                    </Button>
                  </TableCell>
                </TableRow>
                <TableRow v-if="loadingRedeemCodes && redeemCodes.length === 0">
                  <TableCell
                    colspan="5"
                    class="py-10 text-center text-xs text-muted-foreground"
                    data-testid="redeem-codes-loading"
                  >
                    {{ t('wallet.redeem.loadingCodes') }}
                  </TableCell>
                </TableRow>
                <TableRow v-if="!loadingRedeemCodes && redeemCodes.length === 0">
                  <TableCell
                    colspan="5"
                    class="py-10"
                  >
                    <EmptyState
                      :title="t('ui.noRedemptionCodes')"
                      :description="t('wallet.redeem.emptyFilteredCodes')"
                    />
                  </TableCell>
                </TableRow>
              </TableBody>
            </Table>
          </div>
        </div>

        <Pagination
          :current="redeemCodePage"
          :total="redeemCodeTotal"
          :page-size="redeemCodePageSize"
          @update:current="handleRedeemCodePageChange"
          @update:page-size="handleRedeemCodePageSizeChange"
        />
      </div>
    </Dialog>

    <!-- 已有批次追加兑换码弹窗（高层级，覆盖在明细抽屉之上） -->
    <Dialog
      v-model:open="appendDialogOpen"
      size="md"
      :z-index="80"
      trap-focus
      data-testid="redeem-append-dialog"
      :title="t('wallet.redeem.appendDialogTitle')"
      :description="t('wallet.redeem.appendDialogDescription')"
    >
      <div
        v-if="appendTargetBatch"
        class="space-y-4 py-1"
      >
        <div class="rounded-xl border border-border/60 bg-muted/30 px-3.5 py-2.5">
          <div class="flex flex-wrap items-center gap-2">
            <span class="text-sm font-medium text-foreground">
              {{ appendTargetBatch.name }}
            </span>
            <span
              class="inline-flex items-center rounded-md px-2 py-0.5 text-[11px] font-medium"
              :class="appendTargetBatch.balance_bucket === 'recharge' ? 'redeem-bucket-pill--recharge' : 'redeem-bucket-pill--gift'"
            >
              {{ bucketLabel(appendTargetBatch.balance_bucket) }}
            </span>
          </div>
          <div class="mt-1 text-xs text-muted-foreground tabular-nums">
            {{ t('ui.faceValue') }} {{ formatCurrency(appendTargetBatch.amount_usd) }} · {{ t('wallet.redeem.currentProgress') }} {{ appendTargetBatch.redeemed_count }} / {{ appendTargetBatch.total_count }} {{ t('wallet.redeem.used') }}
          </div>
        </div>

        <div class="space-y-2">
          <Label for="redeem-append-count">{{ t('wallet.redeem.appendCountLabel') }}</Label>
          <Input
            id="redeem-append-count"
            v-model.number="appendCount"
            type="number"
            min="1"
            max="5000"
            step="1"
            :disabled="submittingAppendCodes"
            @keydown.esc.stop="appendDialogOpen = false"
            @keydown.enter.prevent="submitAppendRedeemCodes"
          />
          <div class="flex flex-wrap items-center gap-1.5">
            <button
              v-for="preset in appendQuickCounts"
              :key="preset"
              type="button"
              :disabled="submittingAppendCodes"
              class="rounded-md border border-border/70 bg-background px-2.5 py-1 text-xs font-medium text-muted-foreground transition-colors hover:border-primary hover:text-foreground disabled:cursor-not-allowed disabled:opacity-50 tabular-nums"
              @click="appendCount = preset"
            >
              +{{ preset }}
            </button>
          </div>
        </div>
      </div>

      <template #footer>
        <Button
          data-testid="redeem-append-confirm-button"
          :disabled="submittingAppendCodes"
          @click="submitAppendRedeemCodes"
        >
          {{ submittingAppendCodes ? '追加中...' : '确认追加' }}
        </Button>
        <Button
          variant="outline"
          :disabled="submittingAppendCodes"
          @click="appendDialogOpen = false"
        >
          {{ t('common.cancel') }}
        </Button>
      </template>
    </Dialog>
  </div>
</template>

<script setup lang="ts">
import { useI18n } from '@/i18n'
const { t } = useI18n()

import { computed, nextTick, onBeforeUnmount, reactive, ref, watch } from 'vue'
import { Check, Copy, Download, Plus, X } from 'lucide-vue-next'
import {
  Badge,
  Button,
  Dialog,
  Input,
  Label,
  Pagination,
  RefreshButton,
  Switch,
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from '@/components/ui'
import { EmptyState } from '@/components/common'
import {
  adminPaymentsApi,
  type RedeemCodeBalanceBucket,
  type RedeemCodeBatch,
  type RedeemCodeRecord,
} from '@/api/admin-payments'
import { useClipboard } from '@/composables/useClipboard'
import { useConfirm } from '@/composables/useConfirm'
import { useToast } from '@/composables/useToast'
import { parseApiError } from '@/utils/errorParser'
import { formatDateTime } from '@/utils/format'
import { log } from '@/utils/logger'
import {
  formatWalletCurrency as formatCurrency,
  redeemCodeStatusBadge,
  redeemCodeStatusLabel,
} from '../utils/walletDisplay'

type GeneratedRedeemCodeItem = { id: string; code: string; masked_code: string }

const { success, error: showError } = useToast()
const { confirmDanger, confirmWarning } = useConfirm()
const { copyToClipboard } = useClipboard()

const loadingRedeemBatches = ref(false)
const loadingRedeemCodes = ref(false)
const submittingRedeemBatch = ref(false)
const submittingAppendCodes = ref(false)
const updatingBucketBatchIds = reactive<Record<string, boolean>>({})
const copiedBatchId = ref<string | null>(null)
const copiedLatestBatchId = ref<string | null>(null)
const copiedAllBatchId = ref<string | null>(null)
let copiedResetTimer: ReturnType<typeof setTimeout> | null = null
let batchListRequestSeq = 0
let redeemCodesRequestSeq = 0
let batchMutationSeq = 0
let appendDialogSessionSeq = 0
let currentAppendDialogSession = 0
let detailDrawerSessionSeq = 0
let currentDetailDrawerSession = 0
const batchBucketSavedSeq: Record<string, number> = {}
const batchBucketSavedValue: Record<string, RedeemCodeBalanceBucket> = {}
const batchNameSavedSeq: Record<string, number> = {}
const batchNameSavedValue: Record<string, string> = {}
const batchAmountSavedSeq: Record<string, number> = {}
const batchAmountSavedValue: Record<string, number> = {}
const batchDisabledSavedSeq: Record<string, number> = {}
const batchLifecycleVersion: Record<string, number> = {}
const pendingAppendRequestIds: Record<string, string> = {}
let appendTriggerElement: HTMLElement | null = null

const inlineEdit = reactive<{
  batchId: string | null
  field: 'name' | 'amount' | null
  value: string
  saving: boolean
  confirming: boolean
}>({
  batchId: null,
  field: null,
  value: '',
  saving: false,
  confirming: false,
})

const createDialogOpen = ref(false)
const appendDialogOpen = ref(false)
const appendTargetBatch = ref<RedeemCodeBatch | null>(null)
const appendCount = ref(10)
const appendQuickCounts = [10, 20, 50, 100] as const
const detailDrawerOpen = ref(false)

const redeemBatches = ref<RedeemCodeBatch[]>([])
const redeemBatchTotal = ref(0)
const redeemBatchPage = ref(1)
const redeemBatchPageSize = ref(20)
const redeemBatchStatusFilter = ref('all')

const redeemCodes = ref<RedeemCodeRecord[]>([])
const redeemCodeTotal = ref(0)
const redeemCodePage = ref(1)
const redeemCodePageSize = ref(20)
const redeemCodeStatusFilter = ref('all')

const selectedRedeemBatchId = ref<string | null>(null)
const currentRedeemBatch = ref<RedeemCodeBatch | null>(null)
const sessionPlainCodesByBatch = reactive<Record<string, GeneratedRedeemCodeItem[]>>({})
const lastAppendedCodesByBatch = reactive<Record<string, GeneratedRedeemCodeItem[]>>({})
const showPlainRedeemCodes = ref(false)

const redeemBatchForm = reactive<{
  name: string
  balance_bucket: RedeemCodeBalanceBucket
  amount_usd: number
  total_count: number
  expires_at: string
  description: string
}>({
  name: '',
  balance_bucket: 'recharge',
  amount_usd: 10,
  total_count: 20,
  expires_at: '',
  description: '',
})

const batchStatusOptions = computed(() => [
  { value: 'all', label: t('ui.allStatuses') },
  { value: 'active', label: t('ui.available4d99c97') },
  { value: 'disabled', label: t('ui.disableda8c3698') },
])

const codeStatusOptions = computed(() => [
  { value: 'all', label: t('ui.allStatuses') },
  { value: 'active', label: t('ui.available4d99c97') },
  { value: 'redeemed', label: t('ui.redeemed') },
  { value: 'disabled', label: t('ui.disableda8c3698') },
])

const currentBatchPlainCodes = computed<GeneratedRedeemCodeItem[]>(() => {
  const batchId = currentRedeemBatch.value?.id
  if (!batchId) return []
  return sessionPlainCodesByBatch[batchId] || []
})

const canRevealPlainRedeemCodes = computed(() => currentBatchPlainCodes.value.length > 0)

watch(redeemBatchStatusFilter, () => {
  redeemBatchPage.value = 1
  void loadBatches()
})

watch(appendDialogOpen, (open) => {
  if (!open) {
    appendDialogSessionSeq += 1
    const trigger = appendTriggerElement
    appendTriggerElement = null
    void nextTick(() => {
      if (trigger?.isConnected) {
        trigger.focus()
      }
    })
  }
})

watch(detailDrawerOpen, (open) => {
  if (!open) {
    detailDrawerSessionSeq += 1
    currentDetailDrawerSession = detailDrawerSessionSeq
    redeemCodesRequestSeq += 1
    loadingRedeemCodes.value = false
  }
})

watch(canRevealPlainRedeemCodes, (enabled) => {
  if (!enabled) {
    showPlainRedeemCodes.value = false
  }
})

onBeforeUnmount(() => {
  if (copiedResetTimer) {
    clearTimeout(copiedResetTimer)
    copiedResetTimer = null
  }
})

function openCreateDialog() {
  createDialogOpen.value = true
}

function isBatchAppendDisabled(batch: RedeemCodeBatch): boolean {
  return (
    Boolean(updatingBucketBatchIds[batch.id])
    || batch.status !== 'active'
    || isBatchExpired(batch)
  )
}

function batchAppendTitle(batch: RedeemCodeBatch): string {
  if (batch.status !== 'active') return '已停用批次不可追加兑换码'
  if (isBatchExpired(batch)) return '已过期批次不可追加兑换码'
  return '在该批次中追加生成更多兑换码'
}

function createAppendRequestId(): string {
  if (typeof crypto !== 'undefined' && typeof crypto.randomUUID === 'function') {
    return crypto.randomUUID()
  }
  return `append-${Date.now()}-${Math.random().toString(36).slice(2, 12)}`
}

function openAppendDialog(batch: RedeemCodeBatch) {
  if (isBatchAppendDisabled(batch)) return
  appendTriggerElement = document.activeElement instanceof HTMLElement ? document.activeElement : null
  currentAppendDialogSession = ++appendDialogSessionSeq
  appendTargetBatch.value = batch
  appendCount.value = 10
  appendDialogOpen.value = true
  void nextTick(() => {
    document.getElementById('redeem-append-count')?.focus()
  })
}

function hasLastAppendedCodes(batchId: string): boolean {
  return (lastAppendedCodesByBatch[batchId]?.length || 0) > 0
}

function hasSeparateLastAppendedCodes(batchId: string): boolean {
  const appendedCount = lastAppendedCodesByBatch[batchId]?.length || 0
  const totalSessionCount = sessionPlainCodesByBatch[batchId]?.length || 0
  return appendedCount > 0 && totalSessionCount > appendedCount
}

function isNewlyAppendedCode(code: RedeemCodeRecord): boolean {
  const appended = lastAppendedCodesByBatch[code.batch_id]
  if (!appended || appended.length === 0) return false
  return appended.some(item => item.id === code.id)
}

function batchCopyButtonLabel(batchId: string): string {
  if (copiedBatchId.value === batchId) return '已复制'
  const appendedCount = lastAppendedCodesByBatch[batchId]?.length || 0
  if (appendedCount > 0) return `复制新增 (${appendedCount})`
  return '复制'
}

function batchCopyButtonTitle(batchId: string): string {
  const appendedCount = lastAppendedCodesByBatch[batchId]?.length || 0
  if (appendedCount > 0) {
    return `仅复制本次追加的 ${appendedCount} 个新兑换码（每行一个），不含历史已发卡密`
  }
  if (hasPlainCodesForBatch(batchId)) {
    return '复制该批次当前会话生成的全部兑换码（每行一个）'
  }
  return '仅当前会话内新生成或追加的码支持复制明文；刷新后服务端不保留明文'
}

function markCopiedFeedback(target: 'row' | 'latest' | 'all', batchId: string) {
  copiedBatchId.value = target === 'row' ? batchId : null
  copiedLatestBatchId.value = target === 'latest' ? batchId : null
  copiedAllBatchId.value = target === 'all' ? batchId : null
  if (copiedResetTimer) clearTimeout(copiedResetTimer)
  copiedResetTimer = setTimeout(() => {
    if (copiedBatchId.value === batchId) copiedBatchId.value = null
    if (copiedLatestBatchId.value === batchId) copiedLatestBatchId.value = null
    if (copiedAllBatchId.value === batchId) copiedAllBatchId.value = null
  }, 1800)
}

async function copyLatestBatchCodes(batch: RedeemCodeBatch) {
  const appended = lastAppendedCodesByBatch[batch.id] || []
  const codes = appended.length > 0 ? appended : (sessionPlainCodesByBatch[batch.id] || [])
  if (codes.length === 0) {
    showError('该批次无当前会话明文兑换码可复制')
    return
  }
  const ok = await copyToClipboard(codes.map(item => item.code).join('\n'), false)
  if (!ok) {
    showError('复制失败，请检查剪贴板权限')
    return
  }
  markCopiedFeedback('row', batch.id)
  if (appended.length > 0) {
    success(`已复制本次新增的 ${codes.length} 个兑换码（每行一个）`)
  } else {
    success(`已复制 ${codes.length} 个兑换码（每行一个）`)
  }
}

async function copyLastAppendedCodes(batch: RedeemCodeBatch) {
  const codes = lastAppendedCodesByBatch[batch.id] || []
  if (codes.length === 0) return
  const ok = await copyToClipboard(codes.map(item => item.code).join('\n'), false)
  if (!ok) {
    showError('复制失败，请检查剪贴板权限')
    return
  }
  markCopiedFeedback('latest', batch.id)
  success(`已复制本次新增的 ${codes.length} 个兑换码（每行一个）`)
}

async function submitAppendRedeemCodes() {
  if (submittingAppendCodes.value) return
  const target = appendTargetBatch.value
  if (!target) return
  const count = Math.trunc(Number(appendCount.value))
  if (!Number.isFinite(count) || count < 1 || count > 5000) {
    showError('追加数量必须在 1 到 5000 之间')
    return
  }

  const signature = `${target.id}:${count}`
  if (!pendingAppendRequestIds[signature]) {
    pendingAppendRequestIds[signature] = createAppendRequestId()
  }
  const requestId = pendingAppendRequestIds[signature]
  const dialogSessionAtStart = currentAppendDialogSession
  const lifecycleAtStart = batchLifecycleVersion[target.id] ?? 0
  const wasDrawerOpenOnTarget = detailDrawerOpen.value && selectedRedeemBatchId.value === target.id
  const drawerSessionAtStart = currentDetailDrawerSession

  submittingAppendCodes.value = true
  try {
    const resp = await adminPaymentsApi.appendRedeemCodes(target.id, count, requestId)
    if (pendingAppendRequestIds[signature] === requestId) {
      delete pendingAppendRequestIds[signature]
    }
    const existing = sessionPlainCodesByBatch[resp.batch.id] || []
    sessionPlainCodesByBatch[resp.batch.id] = [...resp.codes, ...existing]
    lastAppendedCodesByBatch[resp.batch.id] = resp.codes

    const stillSameDialogSession =
      appendDialogOpen.value
      && appendTargetBatch.value?.id === target.id
      && currentAppendDialogSession === dialogSessionAtStart
      && appendDialogSessionSeq === dialogSessionAtStart
    if (stillSameDialogSession) {
      appendDialogOpen.value = false
      appendTargetBatch.value = null
    }
    success(`已向「${resp.batch.name}」追加 ${resp.codes.length} 个兑换码`)
    await loadBatches({ refreshDrawer: false })

    const batchStillLive =
      (batchLifecycleVersion[target.id] ?? 0) === lifecycleAtStart
      && resp.batch.status === 'active'
    if (!batchStillLive) {
      return
    }
    if (wasDrawerOpenOnTarget) {
      if (
        detailDrawerOpen.value
        && selectedRedeemBatchId.value === target.id
        && currentDetailDrawerSession === drawerSessionAtStart
      ) {
        await openBatchDetailDrawer(resp.batch)
      }
    } else if (
      stillSameDialogSession
      && !detailDrawerOpen.value
      && currentDetailDrawerSession === drawerSessionAtStart
    ) {
      await openBatchDetailDrawer(resp.batch)
    }
  } catch (error) {
    log.error('追加兑换码失败:', error)
    showError(parseApiError(error, '追加兑换码失败'))
  } finally {
    submittingAppendCodes.value = false
  }
}

function bucketLabel(bucket: string | undefined | null): string {
  return bucket === 'recharge' ? '充值余额' : '赠款余额'
}

function usagePercent(batch: RedeemCodeBatch): number {
  if (!batch.total_count || batch.total_count <= 0) return 0
  return Math.min(100, Math.max(0, Math.round((batch.redeemed_count / batch.total_count) * 100)))
}

function hasPlainCodesForBatch(batchId: string): boolean {
  return (sessionPlainCodesByBatch[batchId]?.length || 0) > 0
}

function applyLatestBatchOverrides(batch: RedeemCodeBatch, startedAfterSeq: number): RedeemCodeBatch {
  let next = batch
  const savedSeq = batchBucketSavedSeq[batch.id] ?? 0
  if (savedSeq > startedAfterSeq && batchBucketSavedValue[batch.id]) {
    next = { ...next, balance_bucket: batchBucketSavedValue[batch.id] }
  }
  const nameSeq = batchNameSavedSeq[batch.id] ?? 0
  if (nameSeq > startedAfterSeq && batchNameSavedValue[batch.id] !== undefined) {
    next = { ...next, name: batchNameSavedValue[batch.id] }
  }
  const amountSeq = batchAmountSavedSeq[batch.id] ?? 0
  if (amountSeq > startedAfterSeq && batchAmountSavedValue[batch.id] !== undefined) {
    next = { ...next, amount_usd: batchAmountSavedValue[batch.id] }
  }
  const disabledSeq = batchDisabledSavedSeq[batch.id] ?? 0
  if (disabledSeq > startedAfterSeq) {
    next = { ...next, status: 'disabled', active_count: 0 }
  }
  return next
}

function canEditBatchAmount(batch: RedeemCodeBatch): boolean {
  return batch.status === 'active' && !isBatchExpired(batch) && batch.active_count > 0
}

function amountEditTitle(batch: RedeemCodeBatch): string {
  if (batch.status !== 'active') return '已停用批次不可修改面额'
  if (isBatchExpired(batch)) return '已过期批次不可修改面额'
  if (batch.active_count <= 0) return '该批次已无未兑换码，不可修改面额'
  return '双击修改面额（仅对剩余未兑换码生效）'
}

function startInlineEdit(batch: RedeemCodeBatch, field: 'name' | 'amount') {
  if (inlineEdit.saving || inlineEdit.confirming) return
  if (field === 'amount' && !canEditBatchAmount(batch)) return
  inlineEdit.batchId = batch.id
  inlineEdit.field = field
  inlineEdit.value = field === 'name' ? batch.name : String(batch.amount_usd)
  void nextTick(() => {
    const input = document.querySelector<HTMLInputElement>('[data-testid="inline-edit-input"]')
    input?.focus()
    input?.select()
  })
}

function cancelInlineEdit() {
  if (inlineEdit.saving || inlineEdit.confirming) return
  inlineEdit.batchId = null
  inlineEdit.field = null
  inlineEdit.value = ''
}

function handleInlineEditBlur() {
  if (inlineEdit.saving || inlineEdit.confirming) return
  cancelInlineEdit()
}

async function saveInlineEdit(batch: RedeemCodeBatch) {
  if (inlineEdit.saving || inlineEdit.confirming) return
  if (inlineEdit.batchId !== batch.id || !inlineEdit.field) return
  const field = inlineEdit.field
  const lifecycleAtStart = batchLifecycleVersion[batch.id] ?? 0

  if (field === 'name') {
    const nextName = String(inlineEdit.value ?? '').trim()
    if (!nextName || nextName.length > 120) {
      showError('批次名称长度需在 1 到 120 字符之间')
      return
    }
    if (nextName === batch.name) {
      cancelInlineEdit()
      return
    }
    inlineEdit.saving = true
    try {
      const resp = await adminPaymentsApi.updateRedeemCodeBatch(batch.id, { name: nextName })
      const updated = resp.batch
      const savedSeq = ++batchMutationSeq
      batchNameSavedSeq[batch.id] = savedSeq
      batchNameSavedValue[batch.id] = updated.name

      const index = redeemBatches.value.findIndex(item => item.id === batch.id)
      if (index >= 0) {
        redeemBatches.value[index] = {
          ...redeemBatches.value[index],
          name: updated.name,
          updated_at: updated.updated_at,
        }
      }
      if (currentRedeemBatch.value?.id === batch.id) {
        currentRedeemBatch.value = {
          ...currentRedeemBatch.value,
          name: updated.name,
          updated_at: updated.updated_at,
        }
      }
      if (appendTargetBatch.value?.id === batch.id) {
        appendTargetBatch.value = {
          ...appendTargetBatch.value,
          name: updated.name,
          updated_at: updated.updated_at,
        }
      }
      inlineEdit.batchId = null
      inlineEdit.field = null
      inlineEdit.value = ''
      success('批次名称已更新')
    } catch (error) {
      log.error('修改批次名称失败:', error)
      showError(parseApiError(error, '修改批次名称失败'))
    } finally {
      inlineEdit.saving = false
    }
    return
  }

  // field === 'amount'
  if (!canEditBatchAmount(batch)) {
    cancelInlineEdit()
    return
  }
  const raw = String(inlineEdit.value ?? '').trim()
  const parsed = Number(raw)
  if (!raw || !Number.isFinite(parsed) || parsed <= 0) {
    showError('请填写大于 0 的有效面额')
    return
  }
  if (Math.abs(parsed - batch.amount_usd) < 1e-9) {
    cancelInlineEdit()
    return
  }

  const confirmMessage = batch.redeemed_count > 0
    ? `确认将批次「${batch.name}」的面额从 ${formatCurrency(batch.amount_usd)} 修改为 ${formatCurrency(parsed)}？仅对剩余 ${batch.active_count} 个未兑换码生效，已兑换的 ${batch.redeemed_count} 笔订单不受影响。`
    : `确认将批次「${batch.name}」的面额从 ${formatCurrency(batch.amount_usd)} 修改为 ${formatCurrency(parsed)}？将对剩余 ${batch.active_count} 个未兑换码生效。`

  inlineEdit.confirming = true
  let confirmed = false
  try {
    confirmed = await confirmWarning(confirmMessage, '确认修改面额')
  } finally {
    inlineEdit.confirming = false
  }
  if (!confirmed) {
    cancelInlineEdit()
    return
  }
  if ((batchLifecycleVersion[batch.id] ?? 0) !== lifecycleAtStart) {
    cancelInlineEdit()
    return
  }

  inlineEdit.saving = true
  try {
    const resp = await adminPaymentsApi.updateRedeemCodeBatch(batch.id, { amount_usd: parsed })
    const updated = resp.batch
    const savedSeq = ++batchMutationSeq
    batchAmountSavedSeq[batch.id] = savedSeq
    batchAmountSavedValue[batch.id] = updated.amount_usd

    if ((batchLifecycleVersion[batch.id] ?? 0) === lifecycleAtStart) {
      const index = redeemBatches.value.findIndex(item => item.id === batch.id)
      if (index >= 0 && redeemBatches.value[index].status === 'active') {
        redeemBatches.value[index] = {
          ...redeemBatches.value[index],
          amount_usd: updated.amount_usd,
          updated_at: updated.updated_at,
        }
      }
      if (currentRedeemBatch.value?.id === batch.id && currentRedeemBatch.value.status === 'active') {
        currentRedeemBatch.value = {
          ...currentRedeemBatch.value,
          amount_usd: updated.amount_usd,
          updated_at: updated.updated_at,
        }
      }
      if (appendTargetBatch.value?.id === batch.id && appendTargetBatch.value.status === 'active') {
        appendTargetBatch.value = {
          ...appendTargetBatch.value,
          amount_usd: updated.amount_usd,
          updated_at: updated.updated_at,
        }
      }
    }
    inlineEdit.batchId = null
    inlineEdit.field = null
    inlineEdit.value = ''
    success(`面额已更新为 ${formatCurrency(updated.amount_usd)}（仅对未兑换码生效）`)
  } catch (error) {
    log.error('修改批次面额失败:', error)
    showError(parseApiError(error, '修改批次面额失败'))
  } finally {
    inlineEdit.saving = false
  }
}

function isBatchExpired(batch: RedeemCodeBatch): boolean {
  if (!batch.expires_at) return false
  const expiresMs = Date.parse(batch.expires_at)
  return Number.isFinite(expiresMs) && expiresMs <= Date.now()
}

function isBucketSwitchDisabled(batch: RedeemCodeBatch): boolean {
  return (
    Boolean(updatingBucketBatchIds[batch.id])
    || batch.status !== 'active'
    || batch.active_count <= 0
    || isBatchExpired(batch)
  )
}

function bucketSwitchTitle(batch: RedeemCodeBatch, target: RedeemCodeBalanceBucket): string {
  if (batch.status !== 'active') return '已停用批次不可修改入账类型'
  if (isBatchExpired(batch)) return '已过期批次不可修改入账类型'
  if (batch.active_count <= 0) return '该批次已无未兑换码'
  return target === 'recharge'
    ? '切换为充值余额入账（对未兑换的码生效）'
    : '切换为赠款余额入账（对未兑换的码生效）'
}

async function updateBatchBucket(batch: RedeemCodeBatch, nextBucket: RedeemCodeBalanceBucket) {
  if (batch.balance_bucket === nextBucket || isBucketSwitchDisabled(batch)) return
  const lifecycleAtStart = batchLifecycleVersion[batch.id] ?? 0
  updatingBucketBatchIds[batch.id] = true
  try {
    const resp = await adminPaymentsApi.updateRedeemCodeBatchBalanceBucket(batch.id, nextBucket)
    const updated = resp.batch
    const savedBucket: RedeemCodeBalanceBucket = updated.balance_bucket === 'recharge' ? 'recharge' : 'gift'
    const savedSeq = ++batchMutationSeq
    batchBucketSavedSeq[batch.id] = savedSeq
    batchBucketSavedValue[batch.id] = savedBucket

    if ((batchLifecycleVersion[batch.id] ?? 0) !== lifecycleAtStart) {
      return
    }
    const index = redeemBatches.value.findIndex(item => item.id === batch.id)
    if (index >= 0) {
      const existing = redeemBatches.value[index]
      if (existing.status === 'active') {
        redeemBatches.value[index] = {
          ...existing,
          balance_bucket: savedBucket,
          updated_at: updated.updated_at,
        }
      }
    }
    if (currentRedeemBatch.value?.id === batch.id && currentRedeemBatch.value.status === 'active') {
      currentRedeemBatch.value = {
        ...currentRedeemBatch.value,
        balance_bucket: savedBucket,
        updated_at: updated.updated_at,
      }
    }
    success(`已切换为「${bucketLabel(savedBucket)}」入账`)
  } catch (error) {
    log.error('更新兑换码批次入账类型失败:', error)
    showError(parseApiError(error, '更新入账类型失败'))
  } finally {
    delete updatingBucketBatchIds[batch.id]
  }
}

async function copyBatchCodes(batch: RedeemCodeBatch) {
  const codes = sessionPlainCodesByBatch[batch.id] || []
  if (codes.length === 0) {
    showError('该批次无当前会话明文兑换码可复制')
    return
  }
  const text = codes.map(item => item.code).join('\n')
  const ok = await copyToClipboard(text, false)
  if (!ok) {
    showError('复制失败，请检查剪贴板权限')
    return
  }
  markCopiedFeedback('all', batch.id)
  success(`已复制 ${codes.length} 个兑换码（每行一个）`)
}

function plainCodeForRecord(code: RedeemCodeRecord): string | null {
  const batchCodes = sessionPlainCodesByBatch[code.batch_id] || []
  return batchCodes.find(item => item.id === code.id)?.code || null
}

async function copySingleCode(code: RedeemCodeRecord) {
  const plain = plainCodeForRecord(code)
  if (!plain) return
  await copyToClipboard(plain)
}

async function loadBatches(options: { refreshDrawer?: boolean } = {}) {
  const { refreshDrawer = true } = options
  const reqSeq = ++batchListRequestSeq
  const startedAfterSeq = batchMutationSeq
  loadingRedeemBatches.value = true
  try {
    const offset = (redeemBatchPage.value - 1) * redeemBatchPageSize.value
    const resp = await adminPaymentsApi.listRedeemCodeBatches({
      status: redeemBatchStatusFilter.value !== 'all' ? redeemBatchStatusFilter.value : undefined,
      limit: redeemBatchPageSize.value,
      offset,
    })
    if (reqSeq !== batchListRequestSeq) return
    const items = resp.items.map(item => applyLatestBatchOverrides(item, startedAfterSeq))
    redeemBatches.value = items
    redeemBatchTotal.value = resp.total

    if (refreshDrawer && selectedRedeemBatchId.value && detailDrawerOpen.value) {
      const latest = items.find(item => item.id === selectedRedeemBatchId.value)
      if (latest) {
        currentRedeemBatch.value = latest
      }
      await loadRedeemCodes(selectedRedeemBatchId.value)
    }
  } catch (error) {
    if (reqSeq !== batchListRequestSeq) return
    log.error('加载兑换码批次失败:', error)
    showError(parseApiError(error, '加载兑换码批次失败'))
  } finally {
    if (reqSeq === batchListRequestSeq) {
      loadingRedeemBatches.value = false
    }
  }
}

async function loadRedeemCodes(batchId = selectedRedeemBatchId.value || undefined) {
  const reqSeq = ++redeemCodesRequestSeq
  if (!batchId) {
    redeemCodes.value = []
    redeemCodeTotal.value = 0
    loadingRedeemCodes.value = false
    return
  }
  const startedAfterSeq = batchMutationSeq
  loadingRedeemCodes.value = true
  try {
    const offset = (redeemCodePage.value - 1) * redeemCodePageSize.value
    const resp = await adminPaymentsApi.listRedeemCodes(batchId, {
      status: redeemCodeStatusFilter.value !== 'all' ? redeemCodeStatusFilter.value : undefined,
      limit: redeemCodePageSize.value,
      offset,
    })
    if (
      reqSeq !== redeemCodesRequestSeq
      || selectedRedeemBatchId.value !== batchId
      || !detailDrawerOpen.value
    ) {
      return
    }
    currentRedeemBatch.value = applyLatestBatchOverrides(resp.batch, startedAfterSeq)
    selectedRedeemBatchId.value = resp.batch.id
    redeemCodes.value = resp.items
    redeemCodeTotal.value = resp.total
  } catch (error) {
    if (reqSeq !== redeemCodesRequestSeq || selectedRedeemBatchId.value !== batchId) {
      return
    }
    log.error('加载兑换码列表失败:', error)
    showError(parseApiError(error, '加载兑换码列表失败'))
  } finally {
    if (reqSeq === redeemCodesRequestSeq) {
      loadingRedeemCodes.value = false
    }
  }
}

function handleRedeemCodeStatusFilterChange(status: string) {
  if (redeemCodeStatusFilter.value === status) return
  redeemCodeStatusFilter.value = status
  if (!selectedRedeemBatchId.value) return
  redeemCodePage.value = 1
  void loadRedeemCodes(selectedRedeemBatchId.value)
}

async function openBatchDetailDrawer(batch: RedeemCodeBatch) {
  currentDetailDrawerSession = ++detailDrawerSessionSeq
  currentRedeemBatch.value = batch
  selectedRedeemBatchId.value = batch.id
  redeemCodes.value = []
  redeemCodeTotal.value = 0
  redeemCodeStatusFilter.value = 'all'
  redeemCodePage.value = 1
  showPlainRedeemCodes.value = hasPlainCodesForBatch(batch.id)
  detailDrawerOpen.value = true
  await loadRedeemCodes(batch.id)
}

function exportBatchCsv(batch: RedeemCodeBatch) {
  const codes = sessionPlainCodesByBatch[batch.id] || []
  if (codes.length === 0) {
    showError('当前批次没有可导出的当前会话明文兑换码')
    return
  }
  const header = ['id', 'batch_name', 'batch_balance_bucket', 'code', 'masked_code']
  const rows = codes.map(code => [code.id, batch.name, batch.balance_bucket, code.code, code.masked_code])
  const csv = [header, ...rows]
    .map(row => row.map(cell => `"${String(cell).replaceAll('"', '""')}"`).join(','))
    .join('\n')
  const blob = new Blob([`\uFEFF${csv}`], { type: 'text/csv;charset=utf-8;' })
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = `redeem-codes-${batch.name}-${batch.id}.csv`
  document.body.appendChild(link)
  link.click()
  document.body.removeChild(link)
  URL.revokeObjectURL(url)
  success(t('ui.csvExported'))
}

async function submitRedeemCodeBatch() {
  if (submittingRedeemBatch.value) return
  if (!redeemBatchForm.name.trim()) {
    showError('请填写批次名称')
    return
  }
  if (!redeemBatchForm.amount_usd || redeemBatchForm.amount_usd <= 0) {
    showError('请填写有效面额')
    return
  }
  if (!redeemBatchForm.total_count || redeemBatchForm.total_count <= 0) {
    showError('请填写有效数量')
    return
  }

  submittingRedeemBatch.value = true
  try {
    const payload = {
      name: redeemBatchForm.name.trim(),
      balance_bucket: redeemBatchForm.balance_bucket,
      amount_usd: redeemBatchForm.amount_usd,
      total_count: redeemBatchForm.total_count,
      expires_at: redeemBatchForm.expires_at ? new Date(redeemBatchForm.expires_at).toISOString() : undefined,
      description: redeemBatchForm.description.trim() || undefined,
    }
    const resp = await adminPaymentsApi.createRedeemCodeBatch(payload)
    sessionPlainCodesByBatch[resp.batch.id] = resp.codes
    success(t('ui.redemptionCodeBatchCreated'))
    createDialogOpen.value = false
    redeemBatchForm.name = ''
    redeemBatchForm.description = ''
    redeemBatchForm.expires_at = ''
    await loadBatches({ refreshDrawer: false })
    await openBatchDetailDrawer(resp.batch)
  } catch (error) {
    log.error('创建兑换码批次失败:', error)
    showError(parseApiError(error, '创建兑换码批次失败'))
  } finally {
    submittingRedeemBatch.value = false
  }
}

function displayRedeemCode(code: RedeemCodeRecord) {
  if (!showPlainRedeemCodes.value || !canRevealPlainRedeemCodes.value) {
    return code.masked_code
  }
  return plainCodeForRecord(code) || code.masked_code
}

function clearPendingAppendRequestIdsForBatch(batchId: string) {
  const prefix = `${batchId}:`
  for (const key of Object.keys(pendingAppendRequestIds)) {
    if (key.startsWith(prefix)) {
      delete pendingAppendRequestIds[key]
    }
  }
}

async function disableRedeemBatch(batchId: string) {
  batchLifecycleVersion[batchId] = (batchLifecycleVersion[batchId] ?? 0) + 1
  clearPendingAppendRequestIdsForBatch(batchId)
  if (inlineEdit.batchId === batchId && inlineEdit.field === 'amount' && !inlineEdit.saving && !inlineEdit.confirming) {
    cancelInlineEdit()
  }
  if (appendTargetBatch.value?.id === batchId) {
    appendDialogOpen.value = false
    appendTargetBatch.value = null
  }
  try {
    const resp = await adminPaymentsApi.disableRedeemCodeBatch(batchId)
    batchDisabledSavedSeq[batchId] = ++batchMutationSeq
    success(t('ui.batchDisabled'))
    const batchIndex = redeemBatches.value.findIndex(item => item.id === batchId)
    if (batchIndex >= 0 && resp?.batch) {
      redeemBatches.value[batchIndex] = resp.batch
    }
    if (selectedRedeemBatchId.value === batchId) {
      if (resp?.batch) {
        currentRedeemBatch.value = resp.batch
      }
      if (detailDrawerOpen.value) {
        await loadRedeemCodes(batchId)
      }
    }
    await loadBatches({ refreshDrawer: selectedRedeemBatchId.value !== batchId })
  } catch (error) {
    log.error('停用兑换码批次失败:', error)
    showError(parseApiError(error, '停用兑换码批次失败'))
  }
}

async function deleteRedeemBatch(batch: RedeemCodeBatch) {
  if (!(await confirmDanger(t('ui.deleteBatchValueThisCannotBeUndone', { name: batch.name }), t('ui.deleteBatch')))) {
    return
  }

  batchLifecycleVersion[batch.id] = (batchLifecycleVersion[batch.id] ?? 0) + 1
  clearPendingAppendRequestIdsForBatch(batch.id)
  if (inlineEdit.batchId === batch.id && !inlineEdit.saving && !inlineEdit.confirming) {
    cancelInlineEdit()
  }
  if (appendTargetBatch.value?.id === batch.id) {
    appendDialogOpen.value = false
    appendTargetBatch.value = null
  }
  try {
    await adminPaymentsApi.deleteRedeemCodeBatch(batch.id)
    success(t('ui.batchDeleted'))
    delete sessionPlainCodesByBatch[batch.id]
    delete lastAppendedCodesByBatch[batch.id]
    if (selectedRedeemBatchId.value === batch.id) {
      detailDrawerOpen.value = false
      selectedRedeemBatchId.value = null
      currentRedeemBatch.value = null
      redeemCodes.value = []
      redeemCodeTotal.value = 0
      showPlainRedeemCodes.value = false
    }
    await loadBatches()
  } catch (error) {
    log.error('删除兑换码批次失败:', error)
    showError(parseApiError(error, '删除兑换码批次失败'))
  }
}

async function disableRedeemCode(codeId: string) {
  try {
    await adminPaymentsApi.disableRedeemCode(codeId)
    success(t('ui.redemptionCodeDisabled'))
    await Promise.all([loadRedeemCodes(), loadBatches()])
  } catch (error) {
    log.error('停用兑换码失败:', error)
    showError(parseApiError(error, '停用兑换码失败'))
  }
}

function handleRedeemBatchPageChange(page: number) {
  redeemBatchPage.value = page
  void loadBatches()
}

function handleRedeemBatchPageSizeChange(size: number) {
  redeemBatchPageSize.value = size
  redeemBatchPage.value = 1
  void loadBatches()
}

function handleRedeemCodePageChange(page: number) {
  redeemCodePage.value = page
  void loadRedeemCodes()
}

function handleRedeemCodePageSizeChange(size: number) {
  redeemCodePageSize.value = size
  redeemCodePage.value = 1
  void loadRedeemCodes()
}

defineExpose({ load: loadBatches })
</script>

<style scoped>
.redeem-filter-pill--active {
  background-color: var(--background);
  color: var(--foreground);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.06);
}

.redeem-bucket-option--recharge,
.redeem-bucket-option--gift {
  background-color: color-mix(in oklch, var(--primary) 15%, var(--background));
  color: var(--primary);
  box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
}

.redeem-bucket-card--recharge,
.redeem-bucket-card--gift {
  border-color: var(--primary);
  background-color: color-mix(in oklch, var(--primary) 7%, var(--background));
}

.redeem-bucket-pill--recharge,
.redeem-bucket-pill--gift {
  background-color: color-mix(in oklch, var(--primary) 13%, transparent);
  color: var(--primary);
}

.redeem-batch-row--active {
  background-color: color-mix(in oklch, var(--primary) 6%, transparent);
}
</style>
