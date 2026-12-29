# G2M-V2 `/v1/radix_digest` Wire Contract v2 (Engine ↔ `g2m-gateway`)

> **Status**: Contract Specification (`schema_version = 2`, backward-recognizing `schema_version = 1` with Fail-Closed `keyspace_mismatch`)  
> **Primary Keyspace**: `hash_scheme = "utf8_canon_sha256_b256_v2"` (zero-tokenizer canonical UTF-8 block chain, integer-only chunking)  
> **Legacy Engine Keyspace**: `hash_scheme = "token_splitmix64_b256_v1"` (token-ID SplitMix64 `PrefixHash128::advance`, incompatible with tokenizer-free HTTP gateways)  
> **Design Rationale**: See §4 (Canonical Keyspace Specification) below.

---

## 1. Why v2 Exists (Fail-Closed Against Silent Keyspace Drift)

In v1 (`schema_version = 1`), the wire contract described 128-bit hex block keys and a bit-exact `sha256_double_hash` Bloom filter, but **omitted `hash_scheme`**. As a result, synthetic `u128` vector tests passed on both sides while production traffic suffered 100% cache misses:

- Legacy engine (`g2m_server`) exported SplitMix64 hashes over **tokenized `int32_t` IDs** (plus vision-encoder BF16 `span.sha256` salts).
- Tokenizer-free gateway (`g2m-gateway`) queried SHA-256 hashes over **UTF-8 text chunks** (plus raw image URL/base64 salts and virtual model aliases).

**v2 Invariant (Zero Silent Degradation)**: Every `/v1/radix_digest` v2 response MUST explicitly declare `hash_scheme` (in JSON body AND `X-G2M-Hash-Scheme` response header). If the backend exports any incompatible or legacy scheme (including `schema_version = 1` without `hash_scheme`), `g2m-gateway` MUST mark the backend `radix_digest_status = "keyspace_mismatch"`, keep `g2m_gw_backend_radix_digest_supported = 0`, emit an `error`-severity `radix_digest_keyspace_mismatch` alert in `GET /health`, and explicitly fall back to local bounded LRU.

---

## 2. Endpoint & Version Negotiation

- **Method & Path**: `GET /v1/radix_digest`
- **Optional Query Parameter (Dual-Index Engines)**:
  - `?hash_scheme=utf8_canon_sha256_b256_v2` (recommended default for HTTP gateways)
  - `?hash_scheme=token_splitmix64_b256_v1` (optional view for token-ID-aware frontends)
- **Response Headers**:
  - `X-G2M-Hash-Scheme: utf8_canon_sha256_b256_v2` (MUST match JSON `hash_scheme`; disagreement fails closed to `probe_error`)
  - `ETag: "<hash_scheme>-<epoch>"` (supports `If-None-Match` → `304 Not Modified`, refreshing freshness only when status is already `supported`)
  - `Vary: X-G2M-Tenant`
  - `Cache-Control: private, no-cache`
- **Legacy Status Codes**:
  - `404` / `405` / `501` → `unsupported_404` (re-probed after `radix_digest_reprobe_404_ms`, default `60,000 ms`).

---

## 3. Fail-Closed Parse & Negotiation Matrix

| `schema_version` | Body `hash_scheme` | Header `X-G2M-Hash-Scheme` | Gateway `RadixDigestStatus` | Alert Code |
| :---: | :--- | :--- | :--- | :--- |
| missing / not `1\|2` | any | any | `probe_error` | `radix_digest_stale_or_error` |
| `1` | missing | missing | `keyspace_mismatch` (inferred `token_splitmix64_b256_v1`) | `radix_digest_keyspace_mismatch` |
| `1` | `"token_splitmix64_b256_v1"` | absent or matching | `keyspace_mismatch` | `radix_digest_keyspace_mismatch` |
| `1` | `"utf8_canon_sha256_b256_v2"` | any | `probe_error` (invalid v1 claim) | `radix_digest_stale_or_error` |
| `2` | missing / empty / non-string | any | `probe_error` | `radix_digest_stale_or_error` |
| `2` | `"<other>"` (e.g. `token_splitmix64_b256_v1`) | absent or matching | `keyspace_mismatch` | `radix_digest_keyspace_mismatch` |
| `2` | any | present and `!= body.hash_scheme` | `probe_error` | `radix_digest_stale_or_error` |
| `2` | `"utf8_canon_sha256_b256_v2"` | absent or matching | `supported` (if `block_tokens >= 1`, optional `canon_spec_version == 2`, and valid Bloom) | None (when fresh) |

On `keyspace_mismatch`, the gateway clears any previously cached digest/ETag for that backend and schedules re-probing after `radix_digest_reprobe_404_ms` so rolling engine upgrades converge automatically without log spam.

---

## 4. Canonical Keyspace Specification (`utf8_canon_sha256_b256_v2`)

All implementations (Rust gateway, C++ engine, Python cross-language oracle in `tools/radix_canon_v2_oracle.py`) MUST be bit-exact and **use zero floating-point arithmetic**.

### 4.1 Request Normalization

1. **Virtual Model Alias Excluded**: The client `model` string (e.g., `"deepseek-auto"` vs `"deepseek-v4.1-flash-g2m-8c"`) is **NOT** hashed into the canonical block chain. Backend model separation uses capability filtering (`supports_model`) and `model_fingerprint`.
2. **Thinking & Reasoning Effort** (aligned with `g2m_server` `parse_thinking_and_effort`):
   - `thinking_flag`: `0` (unspecified), `1` (`true`), `2` (`false`). Checked from `enable_thinking` then `chat_template_kwargs.{enable_thinking,thinking}`.
   - `effort_byte`: `low -> 50`, `medium -> 65`, `high -> 75`, `xhigh -> 90`, `max -> 100`, integer `1..=100`, or `255` (unspecified). String `none`/`off` sets `thinking_flag = 2`. Missing `enable_thinking` with valid effort implies `thinking_flag = 1`.
3. **Tools, `tool_choice`, and `parallel_tool_calls`**:
   - If `tool_choice == "none"` or `tools` is absent/`[]`: `tools_hash = [0u8; 32]`.
   - Otherwise `tools_hash = SHA256(canonical_json(tools))` where JSON objects have lexicographically sorted keys, compact separators (`,`, `:`), and deterministic **RFC-8785 (JCS / ECMAScript `Number::toString`)** finite float serialization (`-0.0 -> "0"`, `1.0 -> "1"`, `1e-6 -> "0.000001"`, `1e-7 -> "1e-7"`, `1e20 -> "100000000000000000000"`, `1e21 -> "1e+21"`).
   - `parallel_tool_calls` uses strict JSON boolean semantics (`false` only when explicitly boolean `false`; omitted or non-boolean defaults to `true`).
   - Whitespace trimming across `reasoning_effort`, `tool_choice`, and media URIs strips strictly ASCII whitespace (` `, `\t`, `\r`, `\n`, `\f` — never `\v` or Unicode whitespace).
   - Non-`none` `tool_choice` (`"required"`, forced `function:<name>`) and `parallel_tool_calls == false` are **NOT** placed in the seed (so switching `"auto"` → `"required"` on Turn 2 preserves 100% of cached prefix blocks). They are appended as a single tail block after the final message anchor:
     - `"\x1etc:required"`
     - `"\x1etc:function:<name>"`
     - `"\x1eptc:false"` (only when `tool_choice != "none"`)
4. **Response Format**: `rf_hash = [0u8; 32]` when absent/`null`/`{}`, otherwise `SHA256(canonical_json(response_format))`.
5. **Seed**:
   ```text
   seed = SHA256("g2m_canon_v2\0" || tools_hash[32] || thinking_flag[1] || effort_byte[1] || rf_hash[32])[0..16]  (big-endian u128)
   ```
6. **Message Segments**:
   - Each chat message yields `(canonical_utf8, media_salts)`:
     - Start with `"role:<role>\n"` (default `"user"`).
     - Optional non-empty `name`: `"\x1ename:<name>\n"`.
     - Optional non-empty `tool_call_id`: `"\x1etool_call_id:<id>\n"`.
     - Optional non-empty `reasoning_content` (fallback `reasoning`): `"\x1ereasoning:<text>\n"`.
     - `content`:
       - String → append raw UTF-8 bytes.
       - Array → `"text"` appends UTF-8 bytes; `"image_url"|"input_image"` appends fixed 5-byte marker `"\x1eimg\n"` and pushes a 32-byte media salt; `"video_url"|"input_video"` appends `"\x1evid\n"` and pushes a 32-byte media salt; unknown part appends `canonical_json(part)`.
     - Non-empty `tool_calls`: append `"\x1etool_calls:"` + `canonical_json(normalized_tool_calls)` where string `function.arguments` that parse as valid JSON are re-serialized canonically with sorted keys.
   - Raw completion requests (`POST /v1/completions` with string `prompt`) emit a single segment `(prompt, [])`.
7. **Multimodal Base64 Redaction (Zero MB Payload in Chunk Buffer)**:
   - Raw image/video base64 payloads NEVER enter `chunk_buf`.
   - `data:<mime>;base64,<payload>`: strip ASCII whitespace and **stream-decode** base64 into SHA-256 → `SHA256("img_b64\0" || decoded_bytes)` (or `"vid_b64\0"`). Malformed data URIs hash trimmed UTF-8 with `"img_raw\0"` / `"vid_raw\0"`.
   - Remote/non-data URLs: `SHA256("img_url\0" || trimmed_url)` (or `"vid_url\0"`).

### 4.2 Integer-Only Block Chunking & Chaining

- `CANON_BLOCK_UNITS_V2 = 1024`
- Per-byte unit cost (branchless integer): `unit(b) = 1 + (b >> 7)` (ASCII = `1`, non-ASCII UTF-8 byte = `2`).
- Walk segment bytes in order, pushing into `chunk_buf` and accumulating `chunk_units`.
- Whenever `chunk_units >= 1024`, flush a block (attaching `media_salts` on the first flushed block of the segment, empty slice thereafter).
- At the end of every segment, **always flush a message-boundary anchor** (attaching `media_salts` if not yet emitted).
- Block hash chain function:
  ```text
  chain_hash_v2(prev, chunk, salts) =
    SHA256(
      "g2m_blk_v2\0"
      || prev_be16
      || u32_be(len(chunk)) || chunk
      || u32_be(len(salts)) || salts[0][32] || ...
    )[0..16]  (big-endian u128)
  ```
- If a request has zero segments, emit `[seed]`.

### 4.3 Tenant Domain Separation (`g2m_radix_tenant_v2`)

```text
tenant_key(key, sanitized_tenant) =
  SHA256("g2m_radix_tenant_v2\0" || sanitized_tenant || "\0" || key_be16)[0..16]  (big-endian u128)
```

- Gateway local `PrefixAffinityTable` and `anchor_key` (WRH seed) ALWAYS apply `tenant_key` using `auth_ctx.prefix_namespace` so two tenants with identical prompts never collide locally.
- Engine `GET /v1/radix_digest` MUST apply `tenant_key` whenever `X-G2M-Tenant` is provided (returning `400` on invalid header characters).
- **Trust Domain Declaration (Single-Tenant / Trusted Internal Cluster)**: Engine `digest_slots_` and `canon_slots_` store physical KV slot keys without per-slot tenant ownership metadata, and `X-G2M-Tenant` performs post-hoc hash domain separation over the shared slot pool for routing isolation. Therefore `/v1/radix_digest` MUST remain bound to a trusted single-tenant / internal-cluster control plane and MUST NOT be exposed to untrusted multi-tenant adversarial probing.

---

## 5. JSON Payload Schema (`200 OK`, `schema_version = 2`)

```json
{
  "schema_version": 2,
  "hash_scheme": "utf8_canon_sha256_b256_v2",
  "canon_spec_version": 2,
  "block_tokens": 256,
  "epoch": 42,
  "instance_id": "dsv41-8c-primary",
  "model_fingerprint": "9f86d081884c7d659a2feaa0c55ad015",
  "kv_pool_utilization": 0.42,
  "total_cached_blocks": 1280,
  "prefix_hashes": [
    "0123456789abcdef0123456789abcdef",
    "fedcba9876543210fedcba9876543210"
  ],
  "bloom_filter": {
    "bits_base64": "AAAA...",
    "num_bits": 65536,
    "num_hashes": 4,
    "hash_alg": "sha256_double_hash"
  }
}
```

### Bloom Filter Wire Specification (`sha256_double_hash`)

1. Serialize 128-bit key `K` as 16 bytes big-endian (`K_be16`).
2. `D = SHA256(K_be16)` (32 bytes).
3. `h1 = u64::from_be_bytes(D[0..8])`, `h2 = u64::from_be_bytes(D[8..16]) | 1`.
4. For `i in 0..num_hashes` (`1 <= num_hashes <= 16`): `bit = (h1.wrapping_add(i.wrapping_mul(h2))) % num_bits`; set/test bit `1 << (bit % 8)` in `bits[bit / 8]`.
5. Standard RFC 4648 Base64 (`+`, `/`, `=`), `num_bits <= 8,388,608`.

---

## 6. OpenAPI 3.1 Fragment

```yaml
openapi: 3.1.0
info:
  title: G2M-V2 Radix Digest Contract
  version: 2.0.0
paths:
  /v1/radix_digest:
    get:
      summary: Export bounded radix prefix-cache digest with explicit hash_scheme negotiation
      operationId: getRadixDigestV2
      parameters:
        - name: hash_scheme
          in: query
          required: false
          schema:
            type: string
            enum: [utf8_canon_sha256_b256_v2, token_splitmix64_b256_v1]
        - name: X-G2M-Tenant
          in: header
          required: false
          schema:
            type: string
      responses:
        "200":
          description: Live radix digest snapshot
          headers:
            X-G2M-Hash-Scheme:
              required: true
              schema:
                type: string
            ETag:
              schema:
                type: string
          content:
            application/json:
              schema:
                type: object
                required: [schema_version, hash_scheme, block_tokens, epoch]
                properties:
                  schema_version:
                    type: integer
                    enum: [1, 2]
                  hash_scheme:
                    type: string
                    minLength: 1
                  canon_spec_version:
                    type: integer
                    const: 2
                  block_tokens:
                    type: integer
                    minimum: 1
                  epoch:
                    type: integer
                    minimum: 0
                  instance_id:
                    type: string
                  model_fingerprint:
                    type: string
                  kv_pool_utilization:
                    type: number
                    minimum: 0.0
                    maximum: 1.0
                  total_cached_blocks:
                    type: integer
                    minimum: 0
                  prefix_hashes:
                    type: array
                    items:
                      type: string
                      pattern: "^[0-9a-fA-F]{1,32}$"
                  bloom_filter:
                    type: object
                    required: [bits_base64, num_bits, num_hashes, hash_alg]
                    properties:
                      bits_base64:
                        type: string
                      num_bits:
                        type: integer
                        minimum: 1
                        maximum: 8388608
                      num_hashes:
                        type: integer
                        minimum: 1
                        maximum: 16
                      hash_alg:
                        type: string
                        const: sha256_double_hash
        "304":
          description: Digest unchanged since ETag epoch (only valid for matching scheme)
        "404":
          description: Endpoint not implemented on legacy engine
```

---

## 7. Gateway Routing & Observability Contract

| Backend `/v1/radix_digest` State | `X-G2M-Prefix-Source` | `g2m_gw_prefix_lookup_mode_total` | `supported` / `keyspace_mismatch` Gauge | `/health` Alert |
| :--- | :--- | :--- | :---: | :--- |
| `v2` + matching `hash_scheme` (fresh) + hit | `radix_digest` | `mode="radix_digest_hit"` | `1` / `0` | None |
| `v2` + matching `hash_scheme` (fresh) + miss | `radix_digest` | `mode="radix_digest_miss"` | `1` / `0` | None |
| `v1` (missing or incompatible scheme) or `v2` incompatible `hash_scheme` | `local_lru_fallback` | `mode="fallback_local_lru_keyspace_mismatch"` | `0` / `1` | `radix_digest_keyspace_mismatch` (`error`) |
| `404` / `405` / `501` | `local_lru_fallback` | `mode="fallback_local_lru_unsupported"` | `0` / `0` | `radix_digest_fallback_local_lru` (`warn`) |
| Stale (`> radix_digest_stale_ms`), header/body conflict, or `5xx`/parse error | `local_lru_fallback` | `mode="fallback_local_lru_stale"` | `0` / `0` | `radix_digest_stale_or_error` (`warn`) |

### Client-Side Prefix Probe Schedule (Unified SSOT)

Unchanged (`prefix_index::build_probe_indices`, `<= 32` zero-alloc probes):
- `len <= 32`: every index descending `len - 1 ..= 0`.
- `len > 32`: deepest `24` tail blocks (`len - 1 ..= len - 24`), followed by `8` strictly descending stride anchors across `0..(len - 24)` ending at `0`.

**Cross-Language Test Fixture**: `tests/fixtures/radix_canon_v2_vectors.json` (generated and verified by `tools/radix_canon_v2_oracle.py`). Both `g2m-gateway` (Rust) and `g2m_server` (C++ engine) MUST pass bit-exact parity against this fixture before enabling v2 in production.
