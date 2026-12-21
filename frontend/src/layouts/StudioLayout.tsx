import { accountName } from '../api/accountName';
import { useState, type ComponentProps } from 'react';
import { useMutation, useQueryClient } from '@tanstack/react-query';
import { Box, Chip, IconButton, Menu, MenuItem, Stack, Tooltip, useMediaQuery } from '@mui/material';
import { Link, NavLink, Outlet, useLocation, useMatches, useNavigate } from 'react-router-dom';
import { authApi, roleLabel } from '../api/users';
import { Breadcrumb, Icon } from '../components/ui';
import { canManageSystem, useAuth } from '../hooks/useAuth';

const groups = [
  { key: 'kb', label: '知识库', icon: 'library', prefixes: ['/knowledge-bases'], links: [
    ['/knowledge-bases', '知识库列表'],
  ] },
  { key: 'documents', label: '文档', icon: 'document', prefixes: ['/documents', '/tasks'], links: [
    ['/documents', '文档列表'], ['/documents/upload', '上传原始文件'], ['/tasks', '任务中心'],
  ] },
  { key: 'retrieval', label: '检索', icon: 'search', prefixes: ['/retrieval'], links: [
    ['/retrieval', '检索实验台'], ['/retrieval/settings', '检索设置'],
  ] },
  { key: 'models', label: '模型', icon: 'model', prefixes: ['/models'], links: [
    ['/models/registry', '模型管理'], ['/models/providers', '服务商管理'], ['/models/defaults', '默认模型'],
    ['/models/observations', '调用统计'],
  ] },
  { key: 'settings', label: '系统设置', icon: 'api', prefixes: ['/settings', '/agent'], links: [
    ['/agent/workflows', '工作流模型配置'],
    ['/settings/infrastructure', '基础设施'], ['/settings/processing', '文档处理'], ['/settings/worker', '任务执行'],
    ['/settings/chunking', '文档切分'], ['/settings/diagnostics', '系统诊断'],
  ] },
  { key: 'personal', label: '个人设置', icon: 'key', prefixes: ['/settings/profile'], links: [
    ['/settings/profile', '个人设置'],
  ] },
] as const;
type Group = typeof groups[number];
const SUPER_ADMIN_ONLY_GROUPS = new Set(['models', 'settings']);
export type BreadcrumbItem = { label: string; to?: string };

function readOpenGroups(): string[] {
  try {
    const value: unknown = JSON.parse(localStorage.getItem('studio.open-groups') ?? '[]');
    return Array.isArray(value) ? value.filter((item): item is string => typeof item === 'string') : [];
  } catch {
    return [];
  }
}

function NavItem({ to, label, icon }: { to: string; label: string; icon: ComponentProps<typeof Icon>['name'] }) {
  return <Tooltip title={label} placement="right">
    <NavLink className="nav-link" to={to} aria-label={label} end><Icon name={icon} /><span className="nav-label">{label}</span></NavLink>
  </Tooltip>;
}

export function StudioLayout() {
  const auth = useAuth();
  const navigate = useNavigate();
  const client = useQueryClient();
  const logout = useMutation({
    mutationFn: authApi.logout,
    onSuccess: () => {
      client.clear();
      navigate('/login', { replace: true, state: { exited: true } });
    },
  });
  const [collapsed, setCollapsed] = useState(() => localStorage.getItem('studio.collapsed') === 'true');
  const [openGroups, setOpenGroups] = useState(readOpenGroups);
  const [closedHere, setClosedHere] = useState('');
  const [menu, setMenu] = useState<{ group: Group; anchor: HTMLElement } | null>(null);
  const narrow = useMediaQuery('(max-width: 900px)');
  const compact = collapsed || narrow;
  const canManageUsers = auth.role === 'ADMIN' || auth.role === 'SUPER_ADMIN';
  const canManageDocuments = auth.role === 'ADMIN' || auth.role === 'SUPER_ADMIN';
  const isSuperAdmin = canManageSystem(auth);
  const visibleLinksFor = (group: Group) => group.links.filter(([to]) => {
    if (to === '/documents') return isSuperAdmin;
    if (to === '/documents/upload' || to === '/tasks') return canManageDocuments;
    if (to === '/retrieval/settings') return isSuperAdmin;
    return true;
  });
  const { pathname } = useLocation();
  const matches = useMatches();
  const items = matches.flatMap((match) => {
    const handle = match.handle as { crumb?: string | ((params: typeof match.params) => BreadcrumbItem) } | undefined;
    if (!handle?.crumb) return [];
    return [typeof handle.crumb === 'string' ? { label: handle.crumb, to: match.pathname } : handle.crumb(match.params)];
  });
  const current = items.pop();
  return <Box className={'shell' + (compact ? ' compact' : '')}>
    <aside className="sidebar">
      <Link to="/" className="brand" aria-label="Document RAG Studio"><span className="brand-mark"><Icon name="studio" size={20} /></span><span className="brand-label">Document RAG Studio</span></Link>
      <nav className="nav-group" aria-label="工作区">
        <NavItem to="/" icon="overview" label="概览" />
        {canManageUsers && <NavItem to="/users" icon="users" label="用户管理" />}
        {canManageUsers && <NavItem to="/workflows" icon="task" label="智能工作台" />}
        {groups.map((group) => {
          if (!isSuperAdmin && SUPER_ADMIN_ONLY_GROUPS.has(group.key)) return null;
          const visibleLinks = visibleLinksFor(group);
          if (!visibleLinks.length) return null;
          const matchesPrefix = group.prefixes.some((prefix) => pathname === prefix || pathname.startsWith(prefix + '/'));
          const active = group.key === 'personal'
            ? pathname === '/settings/profile'
            : matchesPrefix && !(group.key === 'settings' && pathname === '/settings/profile');
          const groupKey = pathname + ':' + group.key;
          const expanded = active ? closedHere !== groupKey : openGroups.includes(group.key);
          const fallback = visibleLinks[0][0];
          const match = visibleLinks.find(([to]) => pathname === to)?.[0] ?? (active ? fallback : '');
          return <div key={group.key}>
            <Tooltip title={compact ? group.label : ''} placement="right">
              <button type="button" className={'nav-link nav-module' + (active ? ' current-module' : '')}
                aria-label={group.label} aria-expanded={compact ? menu?.group.key === group.key : expanded}
                onClick={(event) => {
                  if (compact) { setMenu({ group, anchor: event.currentTarget }); return; }
                  if (active) setClosedHere(expanded ? groupKey : '');
                  const next = expanded ? openGroups.filter((key) => key !== group.key) : [...openGroups, group.key];
                  setOpenGroups(next);
                  localStorage.setItem('studio.open-groups', JSON.stringify(next));
                }}>
                <Icon name={group.icon} />
                <span className="nav-label">{group.label}</span>
                <span className="nav-arrow" aria-hidden>{expanded ? '▾' : '▸'}</span>
              </button>
            </Tooltip>
            {!compact && expanded && <div className="nav-subgroup">
              {visibleLinks.map(([to, label]) => <Link className={'nav-link' + (match === to ? ' active' : '')}
                aria-current={match === to ? 'page' : undefined} to={to} key={to}>{label}</Link>)}
            </div>}
          </div>;
        })}
        <Menu open={Boolean(menu)} anchorEl={menu?.anchor} onClose={() => setMenu(null)}>
          {(menu ? visibleLinksFor(menu.group) : []).map(([to, label]) => <MenuItem component={Link} to={to} key={to}
            selected={pathname === to} onClick={() => setMenu(null)}>{label}</MenuItem>)}
        </Menu>
      </nav>
      <Box className="side-footer">
        {!narrow && <Tooltip title={collapsed ? '展开侧栏' : '折叠侧栏'}><IconButton
          aria-label={collapsed ? '展开侧栏' : '折叠侧栏'} onClick={() => {
            setCollapsed(!collapsed);
            localStorage.setItem('studio.collapsed', String(!collapsed));
          }}><Icon name="collapse" /></IconButton></Tooltip>}
        <Tooltip title="API 文档"><IconButton component="a" href="/docs" target="_blank" rel="noreferrer"
          aria-label="API 文档"><Icon name="api" /></IconButton></Tooltip>
      </Box>
    </aside>
    <Box className="work-area"><Box component="header" className="topbar">
      <Breadcrumb items={[{ label: '工作区', to: '/' }, ...items, ...(current ? [{ label: current.label }] : [])]} />
      <Stack direction="row" alignItems="center" gap={0.5} sx={{ ml: 'auto', pl: 2 }}>
        <Tooltip title={`${auth.employee_id} · ${roleLabel[auth.role]}`} arrow>
          <Chip size="small" label={compact ? accountName(auth.name) : `${accountName(auth.name)} · ${roleLabel[auth.role]}`} />
        </Tooltip>
        <Tooltip title="个人设置" arrow>
          <IconButton component={Link} to="/settings/profile" size="small" aria-label="个人设置">
            <Icon name="key" size={18} />
          </IconButton>
        </Tooltip>
        <Tooltip title="退出登录" arrow>
          <IconButton
            size="small"
            aria-label="退出登录"
            disabled={logout.isPending}
            onClick={() => logout.mutate()}
          >
            <Icon name="logout" size={18} />
          </IconButton>
        </Tooltip>
      </Stack>
    </Box><Box component="main" className="workspace"><Outlet /></Box></Box>
  </Box>;
}
