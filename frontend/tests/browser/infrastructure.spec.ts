import { expect, test, type Locator } from '@playwright/test';

const origin = process.env.CDP_S3_LAB_URL;
const admin = process.env.CDP_S1_LAB_ADMIN_TOKEN;

async function replace(card: Locator, label: string, value: string) {
  await card.getByRole('combobox', { name: new RegExp(`${label} 操作`) }).click();
  await card.page().getByRole('option', { name: '替换', exact: true }).click();
  await card.getByLabel(`新 ${label}`).fill(value);
}

test('configures and activates each real isolated infrastructure service', async ({ page }, info) => {
  test.skip(!origin || !admin, 'Requires the dedicated S3 infrastructure lab');
  expect(origin).toBe('http://127.0.0.1:28194');
  if (!origin || !admin) return;
  test.setTimeout(120000);
  page.setDefaultTimeout(12000);
  await page.goto(origin + '/ui-v2/#/settings/infrastructure');
  await page.getByRole('button', { name: '解锁管理操作' }).click();
  await page.getByLabel('管理 Token').fill(admin);
  await page.getByRole('button', { name: '解锁', exact: true }).click();
  await page.getByRole('button', { name: /^PostgreSQL/ }).click();
  await expect(page.getByText('来源 Bootstrap · 连接配置已锁定')).toBeVisible();
  await expect(page.getByRole('button', { name: '测试当前配置', exact: true })).toBeVisible();
  await expect(page.getByText('未配置', { exact: true })).toHaveCount(3);
  await expect(page.getByText(/下载.*Patch|宿主机 Apply/)).toHaveCount(0);

  for (const [service, endpoint] of [['MinIO', 'http://objects:9000'], ['Milvus', 'http://vectors:19530'], ['MinerU', 'http://parser:18080']]) {
    const title = page.getByRole('button', { name: new RegExp(`^${service}`) });
    await title.click();
    const card = title.locator('xpath=ancestor::*[contains(@class,"MuiAccordion-root")]');
    await card.getByLabel('Endpoint（HTTP / HTTPS）').fill(endpoint);
    if (service === 'MinIO') {
      await card.getByLabel('原始文件 Bucket').fill('cdp-s3-originals');
      await card.getByLabel('处理产物 Bucket').fill('cdp-s3-artifacts');
      await card.getByLabel('图片及 Caption Bucket').fill('cdp-s3-assets');
      await replace(card, 'Access Key', 's3-test-admin');
      await replace(card, 'Secret Key', 's3-isolated-only-minio-pass');
    } else if (service === 'Milvus') {
      await card.getByLabel('业务数据库').fill('cdp_s3_vectors');
      await replace(card, 'Token', 'root:Milvus');
    }
    await card.getByText('启用此服务', { exact: true }).click();
    const save = card.getByRole('button', { name: '保存', exact: true });
    await expect(save).toBeDisabled();
    await card.getByRole('button', { name: '测试草稿' }).click();
    if (service !== 'MinerU') {
      await card.getByRole('button', { name: '初始化专属资源' }).click();
      await page.getByRole('button', { name: '确认创建' }).click();
      await expect(card.getByRole('button', { name: '初始化专属资源' })).toHaveCount(0);
      await card.getByRole('button', { name: '测试草稿' }).click();
    }
    await expect(save).toBeEnabled({ timeout: 30000 });
    await save.click();
    await expect(card.getByText('保存成功')).toBeVisible({ timeout: 30000 });
    await expect(title).toContainText('已配置');
    await expect(title).not.toContainText(/r\d+/);
    expect(await (await page.request.get(origin + '/api/v1/settings/infrastructure-runtime/' + service.toLowerCase())).json()).toMatchObject({ revision: 1 });
    await expect(card.locator('input[type=password]')).toHaveCount(0);
    await card.getByRole('button', { name: '测试当前配置' }).click();
    await expect(card.getByText('连接正常')).toBeVisible({ timeout: 15000 });
  }
  await page.screenshot({ path: info.outputPath('infrastructure-saved.png'), fullPage: true });
});
