import { Box, Tooltip, Typography } from '@mui/material';
import { ResourceTitle } from '../../components/ResourceList';

export function documentTitle({ display_title, name, document_id, current_source }: {
  display_title?: string | null; name: string; document_id: string; current_source?: { filename: string } | null;
}) {
  return display_title?.trim() || name?.trim() || current_source?.filename.trim() || document_id || '文档';
}

// Callers supply the title for the exact source version in their response.
export function DocumentTitle({ title, original, heading = false }: {
  title: string; original?: string | null; heading?: boolean;
}) {
  const secondary = original?.trim();
  const showOriginal = !!secondary && secondary !== title.trim();
  if (heading) return <Box minWidth={0} flex={1} sx={{ overflowWrap: 'anywhere' }}>
    <Typography component="h1" fontSize={{ xs: 20, sm: 24 }} fontWeight={780} lineHeight={1.3}>{title}</Typography>
    {showOriginal && <Typography variant="body2" mt={0.5} color="text.secondary">{secondary}</Typography>}
  </Box>;
  return <Box minWidth={0} maxWidth="100%">
    <ResourceTitle name={title} />
    {showOriginal && <Tooltip title={secondary} arrow describeChild>
      <Typography noWrap component="div" variant="caption" color="text.secondary">{secondary}</Typography>
    </Tooltip>}
  </Box>;
}
