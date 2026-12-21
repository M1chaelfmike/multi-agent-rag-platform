export function accountName(value?: string | null) {
  const name = value?.trim();
  if (!name) return '未知账号';
  return /^[?？�]+$/u.test(name) ? '姓名不可用' : name;
}
