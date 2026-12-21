import { randomUUID } from 'node:crypto';
import { expect, test } from '@playwright/test';

for (const [employee, role] of [
  ['SUPERADMIN', 'SUPER_ADMIN'], ['ADMIN01', 'ADMIN'], ['USER01', 'USER'],
]) {
  test(role + ' must change the initial password before opening a workspace', async ({ page, baseURL }) => {
    const initial = randomUUID();
    const replacement = randomUUID();
    let signedIn = false;
    let changed = false;
    const unexpected: string[] = [];
    await page.route('**/*', route => {
      const request = route.request();
      const url = new URL(request.url());
      if (url.origin !== new URL(baseURL!).origin) return route.abort();
      if (url.pathname.startsWith('/ui-v2/')) return route.continue();
      const path = url.pathname.replace(/^\/api\/v1/, '');
      if (path === '/setup/status') {
        return route.fulfill({ json: { configured: true, state: 'DATABASE_READY', database_ready: true } });
      }
      if (path === '/auth/session') {
        if (!signedIn) return route.fulfill({ status: 401, json: { detail: 'AUTHENTICATION_REQUIRED' } });
        return route.fulfill({ json: {
          employee_id: employee, name: role, role, principal_id: employee, password_change_required: !changed,
        } });
      }
      if (path === '/auth/login') {
        const body = request.postDataJSON();
        signedIn = body.employee_id === employee && body.password === initial;
        return route.fulfill({ status: signedIn ? 204 : 401 });
      }
      if (path === '/users/me/password') {
        const body = request.postDataJSON();
        if (signedIn && body.current_password === initial && body.new_password === replacement
            && body.new_password_confirm === replacement && request.headers()['x-cdp-csrf'] === '1') {
          signedIn = false;
          changed = true;
          return route.fulfill({ status: 204 });
        }
      }
      unexpected.push(path);
      return route.fulfill({ status: 403, json: { detail: 'FORBIDDEN' } });
    });
    await page.goto('/ui-v2/#/models/registry');
    await page.getByLabel('员工工号').fill(employee);
    await page.locator('input[type=password]').fill(initial);
    await page.getByRole('button', { name: '登录', exact: true }).click();
    await expect(page.getByText('首次登录，请修改初始密码')).toBeVisible();
    await page.goto('/ui-v2/#/retrieval');
    await page.reload();
    await expect(page.getByText('首次登录，请修改初始密码')).toBeVisible();
    await expect(page.getByRole('button', { name: '退出登录' })).toBeVisible();
    const inputs = page.locator('input[type=password]');
    await expect(inputs).toHaveCount(3);
    for (const input of await inputs.all()) await input.fill(initial);
    const save = page.getByRole('button', { name: '修改密码', exact: true });
    await save.click();
    await expect(page.getByText('新密码不能与初始密码相同。')).toBeVisible();
    await inputs.nth(1).fill(replacement);
    await inputs.nth(2).fill(replacement);
    await save.click();
    await expect(page.getByText('密码已更新，请使用新密码重新登录。')).toBeVisible();
    expect(changed).toBe(true);
    expect(unexpected).toEqual([]);
  });
}
