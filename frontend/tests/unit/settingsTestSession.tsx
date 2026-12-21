import type { ComponentProps, ReactNode } from 'react';
import { useQuery } from '@tanstack/react-query';
import { api } from '../../src/api/client';
import { SettingsEditor } from '../../src/features/settings/SystemSettings';
import { AuthProvider } from '../../src/hooks/useAuth';

export function SettingsTestSession({ children, role = 'SUPER_ADMIN' }: { children: ReactNode; role?: 'SUPER_ADMIN' | 'ADMIN' }) {
  return <AuthProvider user={{ principal_id: 'super-1', employee_id: 'E0001',
    name: '测试管理员', role, can_view_confidential: role === 'SUPER_ADMIN' }}>
    {children}
  </AuthProvider>;
}

// Preserve the old cards' restore and revision checks at component level.
// V5 routes keep their managed processing settings and read-only Worker page.
export function LegacyEditorFixture({ section }: { section: 'worker' | 'processing' | 'chunking' }) {
  const query = useQuery({
    queryKey: ['legacy-fixture', section],
    queryFn: ({ signal }) => api<ComponentProps<typeof SettingsEditor>['data']>('/settings/' + section, { signal }),
  });
  return query.data ? <SettingsEditor section={section} data={query.data} readOnly={false}
    refreshing={query.isFetching} reload={() => void query.refetch()} /> : null;
}
