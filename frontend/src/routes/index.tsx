import { Button, Stack } from '@mui/material';
import { createHashRouter, Link, Navigate } from 'react-router-dom';
import { EmptyState, LoadingState } from '../components/ui';
import { StudioLayout } from '../layouts/StudioLayout';
import { Overview } from '../features/overview/Overview';
import { BootstrapGate } from '../features/setup/Bootstrap';
import { LoginPage } from '../features/setup/LoginPage';
import { ProfileSettings } from '../features/settings/ProfileSettings';
import { UserManagement } from '../features/settings/UserManagement';
import { AdminRoute, AuthGate, SuperAdminRoute } from '../hooks/useAuth';

export const workspaceRoutes = {
  element: <StudioLayout />,
  hydrateFallbackElement: <LoadingState />,
  children: [
    { index: true, element: <Overview />, handle: { crumb: '概览' } },
    { path: 'knowledge-bases', handle: { crumb: '知识库' }, children: [
      { index: true, lazy: async () => ({ Component: (await import('../features/knowledge-bases/KnowledgeBases')).KnowledgeBases }) },
      { path: ':kbId', handle: { crumb: '知识库工作区' },
        lazy: async () => ({ Component: (await import('../features/knowledge-bases/KnowledgeBaseWorkspace')).KnowledgeBaseWorkspace }) },
    ] },
    { path: 'documents', handle: { crumb: '文档' }, children: [
      { index: true, lazy: async () => {
        const { DocumentLibrary } = await import('../features/documents/DocumentLibraryV3');
        return { Component: () => <SuperAdminRoute><DocumentLibrary /></SuperAdminRoute> };
      } },
      { path: 'upload', handle: { crumb: '上传文档' },
        lazy: async () => {
          const { UploadPage } = await import('../features/documents/UploadPage');
          return { Component: () => <AdminRoute><UploadPage /></AdminRoute> };
        } },
      { path: ':documentId', handle: { crumb: '文档详情' }, lazy: async () => ({ Component: (await import('../features/documents/DocumentManagementDetailsV3')).DocumentManagementDetails }) },
    ] },
    { path: 'tasks', handle: { crumb: '任务中心' },
      lazy: async () => {
        const { Tasks } = await import('../features/processing/Tasks');
        return { Component: () => <AdminRoute><Tasks /></AdminRoute> };
      } },
    { path: 'users', element: <AdminRoute><UserManagement /></AdminRoute>, handle: { crumb: '用户管理' } },
    { path: 'workflows', handle: { crumb: '智能工作台' }, lazy: async () => {
      const { WorkflowPage } = await import('../features/workflow/WorkflowPage');
      return { Component: () => <AdminRoute><WorkflowPage /></AdminRoute> };
    } },
    { path: 'retrieval', handle: { crumb: '检索实验台' }, lazy: async () => ({ Component: (await import('../features/retrieval/RetrievalConsole')).RetrievalConsole }) },
    { path: 'models', element: <SuperAdminRoute><Navigate to="/models/registry" replace /></SuperAdminRoute> },
    { path: 'models/registry', handle: { crumb: '模型管理' }, lazy: async () => {
      const { CanonicalRegistry } = await import('../features/models/CanonicalRegistry');
      return { Component: () => <SuperAdminRoute><CanonicalRegistry /></SuperAdminRoute> };
    } },
    { path: 'models/defaults', handle: { crumb: '默认模型' }, lazy: async () => {
      const { CanonicalDefaults } = await import('../features/models/CanonicalDefaults');
      return { Component: () => <SuperAdminRoute><CanonicalDefaults /></SuperAdminRoute> };
    } },
    { path: 'models/observations', handle: { crumb: '调用统计' }, lazy: async () => {
      const { ObservationsPage } = await import('../features/models/Models');
      return { Component: () => <SuperAdminRoute><ObservationsPage /></SuperAdminRoute> };
    } },
    { path: 'agent/node-model-profiles', element: <SuperAdminRoute><Navigate to="/agent/workflows" replace /></SuperAdminRoute> },
    { path: 'agent/workflows', handle: { crumb: '工作流模型配置' },
      lazy: async () => {
        const { NodeModelProfiles } = await import('../features/agent/NodeModelProfiles');
        return { Component: () => <SuperAdminRoute><NodeModelProfiles /></SuperAdminRoute> };
      } },
    { path: 'agent/workflows/:graphKey/:graphVersion', handle: { crumb: '节点模型配置' },
      lazy: async () => {
        const { NodeModelProfiles } = await import('../features/agent/NodeModelProfiles');
        return { Component: () => <SuperAdminRoute><NodeModelProfiles /></SuperAdminRoute> };
      } },
    ...([
      ['settings/infrastructure', 'infrastructure', '基础设施'], ['settings/processing', 'processing', '文档处理'],
      ['settings/worker', 'worker', '任务执行'], ['settings/chunking', 'chunking', '文档切分'],
      ['retrieval/settings', 'retrieval', '检索设置'], ['models/providers', 'providers', '服务商管理'],
    ] as const).map(([path, section, crumb]) => ({
      path, handle: { crumb }, lazy: async () => {
        const { SystemSettings } = await import('../features/settings/SystemSettings');
        return { Component: () => <SuperAdminRoute><SystemSettings section={section} /></SuperAdminRoute> };
      },
    })),
    { path: 'settings/diagnostics', handle: { crumb: '系统诊断' },
      lazy: async () => {
        const { Diagnostics } = await import('../features/settings/SystemSettings');
        return { Component: () => <SuperAdminRoute><Diagnostics /></SuperAdminRoute> };
      } },
    { path: 'settings/profile', element: <ProfileSettings />, handle: { crumb: '个人设置' } },
    { path: '*', element: <Stack><EmptyState title="页面不存在" action={<Button component={Link} to="/" variant="outlined">返回概览</Button>} /></Stack> },
  ],
};

export const router = createHashRouter([{
  element: <BootstrapGate />,
  children: [
    { path: 'setup', element: null },
    { element: <AuthGate />, children: [
      { path: 'login', element: <LoginPage /> },
      workspaceRoutes,
    ] },
  ],
}]);
