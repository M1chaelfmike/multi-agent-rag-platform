import { createContext, useContext, useLayoutEffect, useState, type ReactNode } from 'react';
import { flushSync } from 'react-dom';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { Alert, Box, Button } from '@mui/material';
import { Navigate, Outlet, useLocation } from 'react-router-dom';
import { authApi, type AuthSession } from '../api/users';
import { ApiError } from '../api/client';
import { LoadingState } from '../components/ui';
import { PasswordChangeForm } from '../features/settings/PasswordChangeForm';

export const authQueryKey = ['auth', 'session'] as const;
export const canManageSystem = (user: AuthSession) => user.role === 'SUPER_ADMIN';
const AuthContext = createContext<AuthSession | null | undefined>(undefined);

function safeReturn(value: unknown) {
  return typeof value === 'string' && value.startsWith('/') && !value.startsWith('//')
    ? value
    : '/';
}

export function AuthProvider({ user, children }: { user: AuthSession; children: ReactNode }) {
  return <AuthContext.Provider value={user}>{children}</AuthContext.Provider>;
}

export function useAuth() {
  const value = useContext(AuthContext);
  if (!value) throw new Error('AuthProvider is required');
  return value;
}

export function AuthGate() {
  const location = useLocation();
  const client = useQueryClient();
  const [suspended, setSuspended] = useState(false);
  useLayoutEffect(() => {
    let transition = 0;
    // Hide the workspace before the browser freezes a back/forward cache entry.
    const hide = (event: PageTransitionEvent) => {
      if (!event.persisted) return;
      transition++;
      flushSync(() => setSuspended(true));
    };
    const restore = (event: PageTransitionEvent) => {
      if (!event.persisted) return;
      const current = ++transition;
      // A restored page can retain a successful session even after logout in another tab.
      flushSync(() => setSuspended(true));
      void client.resetQueries({ queryKey: authQueryKey, exact: true })
        .finally(() => { if (transition === current) setSuspended(false); });
    };
    window.addEventListener('pagehide', hide);
    window.addEventListener('pageshow', restore);
    return () => {
      transition++;
      window.removeEventListener('pagehide', hide);
      window.removeEventListener('pageshow', restore);
    };
  }, [client]);
  const session = useQuery({
    queryKey: authQueryKey,
    queryFn: ({ signal }) => authApi.session(signal),
    retry: false,
    gcTime: 0,
    staleTime: 0,
    refetchInterval: 30000,
  });
  const user = session.isSuccess && !suspended ? session.data : null;
  const identity = user && JSON.stringify([
    user.principal_id, user.role, user.can_view_confidential, !!user.password_change_required,
  ]);
  const [activeIdentity, setActiveIdentity] = useState<string | null>(null);
  useLayoutEffect(() => {
    if (activeIdentity === identity) return;
    // The previous workspace has unmounted. Cancel its queries before mounting the next one.
    client.removeQueries({ predicate: ({ queryKey }) =>
      queryKey[0] !== 'auth' && queryKey[0] !== 'bootstrap-status' });
    client.getMutationCache().clear();
    setActiveIdentity(identity);
  }, [activeIdentity, client, identity]);
  if (suspended || activeIdentity !== identity) return <LoadingState />;
  const loginState = location.state as { from?: string; changed?: boolean; exited?: boolean } | null;

  if (location.pathname === '/login' && (loginState?.changed || loginState?.exited)) return <Outlet />;
  if (session.isPending) return <LoadingState />;
  if (session.isError) {
    if (session.error instanceof ApiError && session.error.status === 401) {
      if (location.pathname === '/login') return <Outlet />;
      const from = location.pathname + location.search;
      return <Navigate to="/login" replace state={{ from }} />;
    }
    return <Box sx={{ p: 3 }}>
      <Alert severity="error" action={
        <Button color="inherit" onClick={() => { void session.refetch(); }}>重试</Button>
      }>无法确认登录状态：{session.error instanceof Error ? session.error.message : '服务不可用'}</Alert>
    </Box>;
  }

  if (session.data.password_change_required) {
    return <Box component="main" sx={{ mx: 'auto', maxWidth: 560, px: 2, py: 6 }}>
      <PasswordChangeForm key={session.data.principal_id} initialAccount={session.data.employee_id} />
    </Box>;
  }
  if (location.pathname === '/login') {
    return <Navigate to={safeReturn(loginState?.from)} replace />;
  }
  return <AuthContext.Provider value={session.data}><Outlet /></AuthContext.Provider>;
}

export function AdminRoute({ children }: { children: ReactNode }) {
  const user = useAuth();
  if (user.role !== 'ADMIN' && user.role !== 'SUPER_ADMIN') {
    return <Navigate to="/" replace />;
  }
  return <>{children}</>;
}

export function SuperAdminRoute({ children }: { children: ReactNode }) {
  const user = useAuth();
  if (!canManageSystem(user)) {
    return <Navigate to="/" replace />;
  }
  return <>{children}</>;
}
