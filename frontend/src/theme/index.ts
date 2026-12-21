import { createTheme } from '@mui/material/styles';

export const theme = createTheme({
  palette: {
    mode: 'light',
    primary: { main: '#4d46c8', dark: '#3932a5', light: '#eeecff' },
    success: { main: '#17764e' }, warning: { main: '#a15e14' }, error: { main: '#b53448' },
    background: { default: '#f7f8fb', paper: '#fff' },
    text: { primary: '#191d32', secondary: '#5b6377' }, divider: '#e3e6ef',
  },
  shape: { borderRadius: 9 },
  typography: {
    fontFamily: 'Inter, "Segoe UI", "Microsoft YaHei", "PingFang SC", system-ui, sans-serif',
    fontSize: 13,
    h4: { fontSize: '1.72rem', fontWeight: 740, letterSpacing: '-0.04em', overflowWrap: 'anywhere' },
    h6: { fontSize: '1rem', fontWeight: 720 },
    button: { textTransform: 'none', fontWeight: 650 },
  },
  components: {
    MuiButton: { defaultProps: { disableElevation: true, size: 'medium' } },
    MuiTextField: { defaultProps: { size: 'small' } },
    MuiSelect: { defaultProps: { size: 'small' } },
    MuiDialogTitle: { styleOverrides: { root: { fontWeight: 720 } } },
    MuiTableCell: { styleOverrides: {
      head: { background: '#f9faff', fontWeight: 660, color: '#515a73', whiteSpace: 'nowrap' },
      root: { borderColor: '#ebedf4', padding: '12px 15px' },
    } },
  },
});
