/**
 * Endpoint codec: converts between the single "Endpoint" string shown in the UI and the
 * underlying configuration fields. Contracts mirror app/core/config_schema.py:
 *  - PostgreSQL: `host` (bare host, no brackets) + `port` (1..65535)
 *  - MinIO: `endpoint` = host[:port] (no scheme / path / userinfo) + `secure` boolean
 *  - Milvus: `uri` = http|https|grpc|grpcs URL, no userinfo / query / fragment
 *  - MinerU / Provider: http|https URL (path preserved), no userinfo / query / fragment
 * The codec never fills in schemes, ports or paths the user did not type and never touches secrets.
 */
export type Scalar = string | number | boolean;
export type Values = Record<string, Scalar | null | undefined>;
export type ParseResult = { ok: true; changes: Record<string, Scalar> } | { ok: false; error: string };

const HOSTNAME = /^(?=.{1,253}$)[A-Za-z0-9_]([A-Za-z0-9_-]{0,61}[A-Za-z0-9_])?(\.[A-Za-z0-9_]([A-Za-z0-9_-]{0,61}[A-Za-z0-9_])?)*$/;
const IPV4 = /^(\d{1,3})\.(\d{1,3})\.(\d{1,3})\.(\d{1,3})$/;

export function isIpv4(value: string): boolean {
  const match = IPV4.exec(value);
  return Boolean(match) && match!.slice(1).every((part) => Number(part) <= 255 && String(Number(part)) === part);
}

export function isIpv6(value: string): boolean {
  if (!/^[0-9A-Fa-f:.]+$/.test(value) || !value.includes(':')) return false;
  const sides = value.split('::');
  if (sides.length > 2) return false;
  const split = (text: string) => (text === '' ? [] : text.split(':'));
  const groups = sides.length === 2 ? [...split(sides[0]!), ...split(sides[1]!)] : split(value);
  let count = 0;
  for (const [index, group] of groups.entries()) {
    if (group.includes('.')) {
      if (index !== groups.length - 1 || !isIpv4(group)) return false;
      count += 2;
    } else if (/^[0-9A-Fa-f]{1,4}$/.test(group)) count += 1;
    else return false;
  }
  return sides.length === 2 ? count <= 7 : count === 8;
}

export function isValidHost(host: string): boolean {
  if (/^\d+(\.\d+){3}$/.test(host)) return isIpv4(host);
  return HOSTNAME.test(host);
}

export function formatHost(host: string): string {
  return host.includes(':') && !host.startsWith('[') ? `[${host}]` : host;
}

export function composeHostPort(host: Scalar | null | undefined, port?: Scalar | null): string {
  if (host === undefined || host === null || host === '') return '';
  const base = formatHost(String(host));
  return port === undefined || port === null || port === '' ? base : `${base}:${String(port)}`;
}

function parsePort(text: string): number | string {
  if (!/^\d+$/.test(text)) return '端口必须是 1–65535 的整数';
  const port = Number(text);
  return port >= 1 && port <= 65535 ? port : '端口必须在 1–65535 之间';
}

type HostPort = { host: string; port?: number } | { error: string };

/** Parse `host`, `host:port`, `[v6]` or `[v6]:port`. Never splits IPv6 literals on colons. */
export function parseHostPort(raw: string): HostPort {
  const text = raw.trim();
  if (!text) return { error: '请输入 Endpoint' };
  if (/\s/.test(text)) return { error: 'Endpoint 不能包含空白字符' };
  if (text.includes('@')) return { error: 'Endpoint 不能包含用户名或密码，请在凭据配置中管理' };
  if (/^[A-Za-z][A-Za-z0-9+.-]*:\/\//.test(text)) return { error: 'Endpoint 不应包含协议，请使用 host:port' };
  if (/[/?#]/.test(text)) return { error: 'Endpoint 不能包含路径、查询参数或片段' };
  if (text.startsWith('[')) {
    const close = text.indexOf(']');
    if (close < 0) return { error: 'IPv6 地址缺少右括号 ]' };
    const host = text.slice(1, close);
    if (!isIpv6(host)) return { error: 'IPv6 地址格式无效' };
    const rest = text.slice(close + 1);
    if (!rest) return { host };
    if (!rest.startsWith(':')) return { error: 'IPv6 地址后只能跟 :端口' };
    const port = parsePort(rest.slice(1));
    return typeof port === 'string' ? { error: port } : { host, port };
  }
  const colons = text.split(':').length - 1;
  if (colons > 1) return { error: isIpv6(text) ? 'IPv6 地址需使用方括号，例如 [::1]:5432' : 'Endpoint 格式无效' };
  const [host, portText] = text.split(':') as [string, string | undefined];
  if (!isValidHost(host)) return { error: '主机名或 IP 格式无效' };
  if (portText === undefined) return { host };
  const port = parsePort(portText);
  return typeof port === 'string' ? { error: port } : { host, port };
}

// ---------- PostgreSQL ----------
export function composePostgres(values: Values): string {
  return composeHostPort(values.host, values.port);
}

export function parsePostgres(input: string): ParseResult {
  const parsed = parseHostPort(input);
  if ('error' in parsed) return { ok: false, error: parsed.error };
  if (parsed.port === undefined) return { ok: false, error: '请提供端口，例如 db:5432' };
  return { ok: true, changes: { host: parsed.host, port: parsed.port } };
}

// ---------- MinIO ----------
export function composeMinio(values: Values): string {
  if (!values.endpoint) return '';
  return `${values.secure ? 'https' : 'http'}://${String(values.endpoint)}`;
}

/** An explicit scheme decides `secure`; a bare host[:port] leaves `secure` untouched. */
export function parseMinio(input: string, currentSecure: boolean): ParseResult {
  const text = input.trim();
  const match = /^([A-Za-z][A-Za-z0-9+.-]*):\/\/(.*)$/.exec(text);
  let secure = currentSecure;
  let rest = text;
  if (match) {
    const scheme = match[1]!.toLowerCase();
    if (scheme !== 'http' && scheme !== 'https') return { ok: false, error: 'MinIO 仅支持 http:// 或 https://' };
    secure = scheme === 'https';
    rest = match[2]!;
  }
  const parsed = parseHostPort(rest);
  if ('error' in parsed) return { ok: false, error: parsed.error };
  return { ok: true, changes: { endpoint: composeHostPort(parsed.host, parsed.port), secure } };
}

// ---------- URL endpoints (Milvus / MinerU / Provider) ----------
export type UrlOptions = { schemes: string[]; requireHttps?: boolean; allowEmpty?: boolean };

export function validateUrlEndpoint(input: string, options: UrlOptions): string | null {
  const text = input.trim();
  if (!text) return options.allowEmpty ? null : '请输入 Endpoint';
  if (/\s/.test(text)) return 'Endpoint 不能包含空白字符';
  const match = /^([A-Za-z][A-Za-z0-9+.-]*):\/\/(.*)$/.exec(text);
  if (!match) return `请包含协议，例如 ${options.schemes[0]}://host:port`;
  const scheme = match[1]!.toLowerCase();
  if (!options.schemes.includes(scheme)) return `协议必须是 ${options.schemes.map((item) => item + '://').join(' / ')}`;
  if (options.requireHttps && scheme !== 'https') return '云端 Provider 必须使用 https://';
  const authority = match[2]!.split(/[/?#]/, 1)[0]!;
  if (authority.includes('@')) return 'Endpoint 不能包含用户名、密码或 API Key';
  if (/[?#]/.test(match[2]!)) return 'Endpoint 不能包含查询参数或片段';
  const parsed = parseHostPort(authority);
  if ('error' in parsed) return parsed.error;
  return null;
}

export function parseUrlEndpoint(input: string, key: string, options: UrlOptions): ParseResult {
  const error = validateUrlEndpoint(input, options);
  // The user's string is stored verbatim: a path such as /v1 is preserved, nothing is added or stripped.
  return error ? { ok: false, error } : { ok: true, changes: { [key]: input.trim() } };
}

export const URL_SCHEMES = { http: ['http', 'https'], milvus: ['http', 'https', 'grpc', 'grpcs'] } as const;

// ---------- spec registry ----------
export type EndpointSpec = {
  id: string;
  label: string;
  /** full config paths folded into this Endpoint input (not rendered as separate inputs) */
  paths: string[];
  compose: (values: Values) => string;
  parse: (input: string, values: Values) => ParseResult;
  hint: string;
};

/** Core codecs use short keys; bind them to full config paths. */
function bind(prefix: string, keys: string[], core: Pick<EndpointSpec, 'compose' | 'parse'>,
  meta: Pick<EndpointSpec, 'id' | 'label' | 'hint'>): EndpointSpec {
  const shorten = (values: Values) => Object.fromEntries(keys.map((key) => [key, values[prefix + key]]));
  return {
    ...meta, paths: keys.map((key) => prefix + key),
    compose: (values) => core.compose(shorten(values)),
    parse: (input, values) => {
      const result = core.parse(input, shorten(values));
      return result.ok
        ? { ok: true, changes: Object.fromEntries(Object.entries(result.changes).map(([key, value]) => [prefix + key, value])) }
        : result;
    },
  };
}

export function endpointSpecs(paths: string[], options: { requireHttps?: boolean } = {}): EndpointSpec[] {
  const has = (path: string) => paths.includes(path);
  const specs: EndpointSpec[] = [];
  for (const path of paths) {
    if (path.endsWith('.database.host') && has(path.replace(/host$/, 'port'))) {
      specs.push(bind(path.replace(/host$/, ''), ['host', 'port'], { compose: composePostgres, parse: parsePostgres },
        { id: path, label: 'Endpoint', hint: 'host:port，例如 db:5432、[::1]:5432。保存草稿时拆分为 Host 与 Port。' }));
    } else if (path.endsWith('.minio.endpoint')) {
      specs.push(bind(path.replace(/endpoint$/, ''), ['endpoint', 'secure'], { compose: composeMinio,
        parse: (input, values) => parseMinio(input, Boolean(values.secure)) },
      { id: path, label: 'Endpoint', hint: 'http(s)://host:port。协议决定 TLS（secure）；不带协议时保持当前 TLS 设置。' }));
    } else if (path.endsWith('.milvus.uri')) {
      specs.push(bind(path.replace(/uri$/, ''), ['uri'], { compose: (v) => String(v.uri ?? ''),
        parse: (input) => parseUrlEndpoint(input, 'uri', { schemes: [...URL_SCHEMES.milvus] }) },
      { id: path, label: 'Endpoint', hint: '支持 http / https / grpc / grpcs，例如 http://milvus:19530。' }));
    } else if (path.endsWith('infrastructure.mineru.api_base_url')) {
      specs.push(bind(path.replace(/api_base_url$/, ''), ['api_base_url'], { compose: (v) => String(v.api_base_url ?? ''),
        parse: (input) => parseUrlEndpoint(input, 'api_base_url', { schemes: [...URL_SCHEMES.http] }) },
      { id: path, label: 'Endpoint', hint: 'http(s)://host:port，例如 http://mineru:18080。' }));
    } else if (/^providers\.providers\.[^.]+\.base_url$/.test(path) || path.endsWith('.retrieval_override.base_url')) {
      const retrieval = path.endsWith('.retrieval_override.base_url');
      specs.push(bind(path.replace(/base_url$/, ''), ['base_url'], { compose: (v) => String(v.base_url ?? ''),
        parse: (input) => parseUrlEndpoint(input, 'base_url', { schemes: [...URL_SCHEMES.http],
          requireHttps: options.requireHttps, allowEmpty: retrieval }) },
      { id: path, label: retrieval ? 'Retrieval Endpoint' : 'Endpoint',
        hint: retrieval ? '独立的检索服务地址，留空则沿用主 Endpoint。保留路径（如 /v1）。' : '保留完整路径（如 /v1），不会被自动裁剪。' }));
    }
  }
  return specs;
}
