#include "bpe.h"
#include "utils.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/*
 * Exact Pure-C GPT-2 Byte-Level BPE Encoder (Zero External Dependencies)
 */

static uint64_t fnv1a_hash(const char *data, size_t len) {
    uint64_t h = LLM_BPE_FNV_OFFSET;
    for (size_t i = 0; i < len; i++) {
        h ^= (uint8_t)data[i];
        h *= LLM_BPE_FNV_PRIME;
    }
    return h;
}

static void ht_init(BPEHashTable *ht, size_t min_items) {
    size_t cap = 64;
    while (cap < min_items * 2 + 16) cap <<= 1;
    ht->capacity = cap;
    ht->entries = (BPEHashEntry *)CALLOC_CHECK(cap, sizeof(BPEHashEntry));
    for (size_t i = 0; i < cap; i++) ht->entries[i].val = -1;
}

static void ht_insert(BPEHashTable *ht, const char *key, uint32_t len, int32_t val) {
    size_t mask = ht->capacity - 1;
    size_t idx = (size_t)fnv1a_hash(key, len) & mask;
    while (ht->entries[idx].val != -1) {
        if (ht->entries[idx].len == len && memcmp(ht->entries[idx].key, key, len) == 0) {
            return; /* Keep first / lowest rank */
        }
        idx = (idx + 1) & mask;
    }
    ht->entries[idx].key = key;
    ht->entries[idx].len = len;
    ht->entries[idx].val = val;
}

static int32_t ht_lookup(const BPEHashTable *ht, const char *key, uint32_t len) {
    if (!ht->entries || ht->capacity == 0) return -1;
    size_t mask = ht->capacity - 1;
    size_t idx = (size_t)fnv1a_hash(key, len) & mask;
    while (ht->entries[idx].val != -1) {
        if (ht->entries[idx].len == len && memcmp(ht->entries[idx].key, key, len) == 0) {
            return ht->entries[idx].val;
        }
        idx = (idx + 1) & mask;
    }
    return -1;
}

/* Build inverse OpenAI GPT-2 unicode-codepoint -> raw byte table (codepoints 0..511). */
static void build_gpt2_unicode_to_byte(int table[512]) {
    for (int i = 0; i < 512; i++) table[i] = -1;
    int seen[256] = {0};
    for (int b = '!'; b <= '~'; b++)   { table[b] = b; seen[b] = 1; }
    for (int b = 0xA1; b <= 0xAC; b++) { table[b] = b; seen[b] = 1; }
    for (int b = 0xAE; b <= 0xFF; b++) { table[b] = b; seen[b] = 1; }
    int extra = 0;
    for (int b = 0; b < 256; b++) {
        if (!seen[b]) {
            table[256 + extra] = b;
            extra++;
        }
    }
}

/* Decode a UTF-8 GPT-2 printable-unicode merge symbol into its raw byte sequence. */
static size_t decode_gpt2_symbol(const char *sym, char *out, size_t max_out, const int u2b[512]) {
    size_t written = 0;
    const unsigned char *p = (const unsigned char *)sym;
    while (*p != '\0' && written < max_out) {
        uint32_t cp = 0;
        if ((*p & 0x80) == 0) {
            cp = *p++;
        } else if ((*p & 0xE0) == 0xC0 && p[1]) {
            cp = ((uint32_t)(p[0] & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
            p += 2;
        } else {
            out[written++] = (char)(*p++);
            continue;
        }
        if (cp < 512 && u2b[cp] >= 0) {
            out[written++] = (char)(uint8_t)u2b[cp];
        } else if (cp < 256) {
            out[written++] = (char)(uint8_t)cp;
        }
    }
    return written;
}

static int load_merges_file(BPEEncoder *bpe, const char *merges_path) {
    FILE *fp = fopen(merges_path, "r");
    if (!fp) return -1;

    int u2b[512];
    build_gpt2_unicode_to_byte(u2b);

    /* First pass: count merge lines to size hash table cleanly */
    size_t count = 0;
    char line[LLM_MAX_CONFIG_LINE_LEN];
    while (fgets(line, sizeof(line), fp) != NULL) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        count++;
    }
    rewind(fp);

    ht_init(&bpe->merge_ranks, count + 16);
    bpe->merge_key_bufs = (char **)CALLOC_CHECK(count + 1, sizeof(char *));
    bpe->num_merges = 0;

    int32_t rank = 0;
    while (fgets(line, sizeof(line), fp) != NULL && bpe->num_merges < count) {
        if (line[0] == '#' || line[0] == '\n' || line[0] == '\r') continue;
        char *sp = strchr(line, ' ');
        if (!sp) continue;
        *sp = '\0';
        char *sym2 = sp + 1;
        size_t l2 = strlen(sym2);
        while (l2 > 0 && (sym2[l2 - 1] == '\n' || sym2[l2 - 1] == '\r' || sym2[l2 - 1] == ' ')) {
            sym2[--l2] = '\0';
        }
        if (line[0] == '\0' || sym2[0] == '\0') continue;

        char b1[256], b2[256];
        size_t n1 = decode_gpt2_symbol(line, b1, sizeof(b1), u2b);
        size_t n2 = decode_gpt2_symbol(sym2, b2, sizeof(b2), u2b);
        if (n1 == 0 || n2 == 0) continue;

        /* Key layout: [uint8 n1][b1 bytes][b2 bytes] — collision-free binary pair key */
        uint32_t key_len = (uint32_t)(1 + n1 + n2);
        char *key = (char *)MALLOC_CHECK(key_len);
        key[0] = (char)(uint8_t)n1;
        memcpy(key + 1, b1, n1);
        memcpy(key + 1 + n1, b2, n2);

        bpe->merge_key_bufs[bpe->num_merges++] = key;
        ht_insert(&bpe->merge_ranks, key, key_len, rank++);
    }
    fclose(fp);
    bpe->has_merges = (bpe->num_merges > 0);
    return 0;
}

int bpe_init(BPEEncoder *bpe, const Tokenizer *tok, const char *merges_path) {
    if (!bpe || !tok || !tok->init_ok) return -1;
    memset(bpe, 0, sizeof(BPEEncoder));
    bpe->tok = tok;

    for (int i = 0; i < LLM_BPE_BYTE_VOCAB; i++) bpe->byte_to_id[i] = -1;
    ht_init(&bpe->vocab_map, tok->vocab_size);

    for (uint32_t i = 0; i < tok->vocab_size; i++) {
        int len = tok->token_lengths[i];
        if (len > bpe->max_token_len) bpe->max_token_len = len;
        if (len == 1) {
            unsigned char b = (unsigned char)tok->token_table[i][0];
            if (bpe->byte_to_id[b] == -1) bpe->byte_to_id[b] = (int)i;
        }
        if (len > 0) {
            ht_insert(&bpe->vocab_map, tok->token_table[i], (uint32_t)len, (int32_t)i);
        }
    }

    if (merges_path && merges_path[0] != '\0') {
        if (load_merges_file(bpe, merges_path) != 0) {
            bpe_free(bpe);
            return -1;
        }
    }
    return 0;
}

static int32_t lookup_merge_rank(const BPEEncoder *bpe,
                                 const char *a, size_t na,
                                 const char *b, size_t nb) {
    if (na == 0 || nb == 0 || na > 255 || 1 + na + nb > 520) return LLM_BPE_RANK_NONE;
    char key[520];
    key[0] = (char)(uint8_t)na;
    memcpy(key + 1, a, na);
    memcpy(key + 1 + na, b, nb);
    int32_t r = ht_lookup(&bpe->merge_ranks, key, (uint32_t)(1 + na + nb));
    return (r >= 0) ? r : LLM_BPE_RANK_NONE;
}

/* Split next GPT-2 pre-token chunk from text[pos..text_len). */
static size_t next_gpt2_chunk(const char *text, size_t pos, size_t text_len) {
    size_t rem = text_len - pos;
    const char *s = text + pos;

    /* English contractions: 's 't 're 've 'm 'll 'd */
    if (s[0] == '\'' && rem >= 2) {
        if (s[1] == 's' || s[1] == 't' || s[1] == 'm' || s[1] == 'd') return 2;
        if (rem >= 3 && ((s[1] == 'r' && s[2] == 'e') ||
                         (s[1] == 'v' && s[2] == 'e') ||
                         (s[1] == 'l' && s[2] == 'l'))) {
            return 3;
        }
    }

    size_t i = 0;
    if (s[0] == ' ' && rem >= 2 && !isspace((unsigned char)s[1])) i = 1;

    unsigned char c = (unsigned char)s[i];
    if (isalpha(c)) {
        while (i < rem && isalpha((unsigned char)s[i])) i++;
        return i;
    }
    if (isdigit(c)) {
        while (i < rem && isdigit((unsigned char)s[i])) i++;
        return i;
    }
    if (!isspace(c)) {
        while (i < rem && !isspace((unsigned char)s[i]) &&
               !isalnum((unsigned char)s[i])) {
            i++;
        }
        return i;
    }

    /* Whitespace run */
    while (i < rem && isspace((unsigned char)s[i])) i++;
    if (i > 1 && pos + i < text_len && !isspace((unsigned char)s[i])) {
        i--; /* Keep final single space attached to the following word */
    }
    return i;
}

static int encode_chunk_bpe(const BPEEncoder *bpe, const char *chunk, size_t len,
                            int *out_tokens, int max_tokens) {
    if (len == 0 || max_tokens <= 0) return 0;

    /* Represent pieces as (offset, length) spans inside `chunk` — zero heap allocs! */
    size_t offsets[LLM_BPE_MAX_WORD_LEN];
    size_t lengths[LLM_BPE_MAX_WORD_LEN];
    size_t n = (len < LLM_BPE_MAX_WORD_LEN) ? len : LLM_BPE_MAX_WORD_LEN;
    for (size_t i = 0; i < n; i++) {
        offsets[i] = i;
        lengths[i] = 1;
    }

    /* Iteratively merge the lowest-rank adjacent pair */
    while (n > 1) {
        int32_t best_rank = LLM_BPE_RANK_NONE;
        size_t best_i = 0;
        for (size_t i = 0; i + 1 < n; i++) {
            int32_t r = lookup_merge_rank(bpe,
                                          chunk + offsets[i], lengths[i],
                                          chunk + offsets[i + 1], lengths[i + 1]);
            if (r < best_rank) {
                best_rank = r;
                best_i = i;
            }
        }
        if (best_rank == LLM_BPE_RANK_NONE) break;

        /* Merge ALL adjacent occurrences matching the winning pair */
        const char *first  = chunk + offsets[best_i];
        size_t      n1     = lengths[best_i];
        const char *second = chunk + offsets[best_i + 1];
        size_t      n2     = lengths[best_i + 1];

        size_t out_n = 0;
        for (size_t i = 0; i < n; ) {
            if (i + 1 < n && lengths[i] == n1 && lengths[i + 1] == n2 &&
                memcmp(chunk + offsets[i], first, n1) == 0 &&
                memcmp(chunk + offsets[i + 1], second, n2) == 0) {
                offsets[out_n] = offsets[i];
                lengths[out_n] = n1 + n2;
                out_n++;
                i += 2;
            } else {
                offsets[out_n] = offsets[i];
                lengths[out_n] = lengths[i];
                out_n++;
                i++;
            }
        }
        n = out_n;
    }

    int written = 0;
    for (size_t i = 0; i < n && written < max_tokens; i++) {
        int32_t tid = ht_lookup(&bpe->vocab_map, chunk + offsets[i], (uint32_t)lengths[i]);
        if (tid >= 0) {
            out_tokens[written++] = tid;
        } else {
            /* Guaranteed byte fallback so bytes are never silently dropped */
            for (size_t j = 0; j < lengths[i] && written < max_tokens; j++) {
                int bid = bpe->byte_to_id[(unsigned char)chunk[offsets[i] + j]];
                if (bid >= 0) out_tokens[written++] = bid;
            }
        }
    }
    return written;
}

int bpe_encode(const BPEEncoder *bpe, const char *text, int *out_tokens, int max_tokens) {
    if (!bpe || !bpe->tok || !text || !out_tokens || max_tokens <= 0) return 0;

    size_t text_len = strlen(text);
    int total = 0;
    size_t pos = 0;

    if (bpe->has_merges) {
        while (pos < text_len && total < max_tokens) {
            size_t clen = next_gpt2_chunk(text, pos, text_len);
            if (clen > LLM_BPE_MAX_WORD_LEN) clen = LLM_BPE_MAX_WORD_LEN;
            total += encode_chunk_bpe(bpe, text + pos, clen, out_tokens + total, max_tokens - total);
            pos += clen;
        }
        return total;
    }

    /* Fast O(1)-hash greedy longest-match with byte fallback when merges.txt is absent */
    while (pos < text_len && total < max_tokens) {
        size_t rem = text_len - pos;
        size_t max_l = (rem < (size_t)bpe->max_token_len) ? rem : (size_t)bpe->max_token_len;
        int matched = 0;
        for (size_t l = max_l; l >= 1; l--) {
            int32_t tid = ht_lookup(&bpe->vocab_map, text + pos, (uint32_t)l);
            if (tid >= 0) {
                out_tokens[total++] = tid;
                pos += l;
                matched = 1;
                break;
            }
        }
        if (!matched) {
            int bid = bpe->byte_to_id[(unsigned char)text[pos]];
            if (bid >= 0) out_tokens[total++] = bid;
            pos++;
        }
    }
    return total;
}

void bpe_free(BPEEncoder *bpe) {
    if (!bpe) return;
    free(bpe->vocab_map.entries);
    free(bpe->merge_ranks.entries);
    if (bpe->merge_key_bufs) {
        for (size_t i = 0; i < bpe->num_merges; i++) {
            free(bpe->merge_key_bufs[i]);
        }
        free(bpe->merge_key_bufs);
    }
    memset(bpe, 0, sizeof(BPEEncoder));
}
