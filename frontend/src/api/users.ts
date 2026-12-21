import { api, pathWith } from './client';

export type UserRole = 'USER' | 'ADMIN' | 'SUPER_ADMIN';
export type AccountStatus = 'ACTIVE' | 'DISABLED' | 'DELETED';

export interface AuthSession {
  principal_id: string;
  employee_id: string;
  name: string;
  role: UserRole;
  can_view_confidential?: boolean;
  password_change_required?: boolean;
}

export interface UserRecord extends AuthSession {
  user_id: string;
  status: AccountStatus;
  can_view_confidential: boolean;
  created_at: string;
  updated_at: string;
  last_login_at: string | null;
}

export interface UserPage {
  items: UserRecord[];
  total: number;
  offset: number;
  limit: number;
}

export interface UserFilters {
  employee_id?: string;
  name?: string;
  role?: UserRole | '';
  status?: AccountStatus | '';
  offset?: number;
  limit?: number;
}

export interface CreateUserInput {
  employee_id: string;
  name: string;
  role: 'USER' | 'ADMIN';
  password: string;
  password_confirm: string;
}

export interface UpdateUserInput {
  name?: string;
  role?: 'USER' | 'ADMIN';
}

export interface ConfidentialPermissionView {
  user_id: string;
  can_view_confidential: boolean;
}

export const authApi = {
  session: (signal?: AbortSignal) => api<AuthSession>('/auth/session', { signal }),
  login: (employeeId: string, password: string) =>
    api<void>('/auth/login', { body: { employee_id: employeeId, password } }),
  logout: () => api<void>('/auth/logout', { method: 'POST' }),
  changePassword: (currentPassword: string, newPassword: string, newPasswordConfirm: string) =>
    api<void>('/users/me/password', {
      method: 'POST',
      body: {
        current_password: currentPassword,
        new_password: newPassword,
        new_password_confirm: newPasswordConfirm,
      },
    }),
};

export const usersApi = {
  list: (params: UserFilters, signal?: AbortSignal) =>
    api<UserPage>(pathWith('/users', {
      employee_id: params.employee_id,
      name: params.name,
      role: params.role,
      status: params.status,
      offset: params.offset,
      limit: params.limit,
    }), { signal }),
  get: (id: string, signal?: AbortSignal) => api<UserRecord>(`/users/${id}`, { signal }),
  create: (body: CreateUserInput) => api<UserRecord>('/users', { method: 'POST', body }),
  update: (id: string, body: UpdateUserInput) =>
    api<UserRecord>(`/users/${id}`, { method: 'PATCH', body }),
  getConfidential: (id: string, signal?: AbortSignal) =>
    api<ConfidentialPermissionView>(`/users/${id}/confidential-permission`, { signal }),
  setConfidential: (id: string, granted: boolean, expected: boolean) =>
    api<ConfidentialPermissionView>(
      `/users/${id}/confidential-permission/${granted ? 'grant' : 'revoke'}`,
      {
        method: 'POST',
        body: { expected_can_view_confidential: expected },
      },
    ),
  updateStatus: (id: string, status: 'ACTIVE' | 'DISABLED') =>
    api<UserRecord>(`/users/${id}/status`, { method: 'PUT', body: { status } }),
  remove: (id: string) => api<void>(`/users/${id}`, { method: 'DELETE' }),
  resetPassword: (id: string, newPassword: string, newPasswordConfirm: string) =>
    api<void>(`/users/${id}/reset-password`, {
      method: 'POST',
      body: {
        new_password: newPassword,
        new_password_confirm: newPasswordConfirm,
      },
    }),
};

export const roleLabel: Record<UserRole, string> = {
  USER: '普通用户',
  ADMIN: '管理员',
  SUPER_ADMIN: '超级管理员',
};

export const accountStatusLabel: Record<AccountStatus, string> = {
  ACTIVE: '启用',
  DISABLED: '停用',
  DELETED: '已删除',
};
