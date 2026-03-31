// Copyright 2024 TiKV Project Authors. Licensed under Apache-2.0.

//! Built-in vector search coprocessor for SPANN index.
//!
//! Receives a query vector and posting keys, fetches posting data from local
//! storage, computes L2 distances, and returns top-N candidates. This avoids
//! shipping raw posting data back to the client.

use std::collections::HashSet;

/// Magic number for the vector search protocol ("VSCH").
const MAGIC: u32 = 0x5653_4348;
const PROTOCOL_VERSION: u32 = 1;

/// Decoded vector search request.
pub struct VectorSearchRequest {
    pub dim: u32,
    pub top_n: u32,
    pub value_type: u32,
    pub meta_data_size: u32,
    pub query_vector: Vec<u8>,
    pub posting_keys: Vec<Vec<u8>>,
}

/// A single (vector_id, distance) result.
pub struct VectorSearchResult {
    pub vector_id: i64,
    pub distance: f32,
}

/// Encoded vector search response.
pub struct VectorSearchResponse {
    pub results: Vec<VectorSearchResult>,
}

impl VectorSearchRequest {
    /// Decode from the binary protocol.
    ///
    /// Layout:
    /// ```text
    /// [magic:4][version:4][dim:4][top_n:4][value_type:4][meta_data_size:4][num_keys:4]
    /// [query_vector: dim * value_size bytes]
    /// [key1_len:4][key1_data:...] [key2_len:4][key2_data:...] ...
    /// ```
    pub fn decode(data: &[u8]) -> Result<Self, String> {
        const HEADER_SIZE: usize = 28;
        if data.len() < HEADER_SIZE {
            return Err(format!(
                "request too short: {} < {}",
                data.len(),
                HEADER_SIZE
            ));
        }

        let magic = u32::from_le_bytes(data[0..4].try_into().unwrap());
        if magic != MAGIC {
            return Err(format!("invalid magic: {:#x}", magic));
        }

        let version = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if version != PROTOCOL_VERSION {
            return Err(format!("unsupported version: {}", version));
        }

        let dim = u32::from_le_bytes(data[8..12].try_into().unwrap());
        let top_n = u32::from_le_bytes(data[12..16].try_into().unwrap());
        let value_type = u32::from_le_bytes(data[16..20].try_into().unwrap());
        let meta_data_size = u32::from_le_bytes(data[20..24].try_into().unwrap());
        let num_keys = u32::from_le_bytes(data[24..28].try_into().unwrap());

        let value_size: usize = match value_type {
            0 | 1 => 1, // UInt8, Int8
            3 => 4,     // Float32
            _ => return Err(format!("unsupported value type: {}", value_type)),
        };

        let query_vec_size = dim as usize * value_size;
        let query_end = HEADER_SIZE + query_vec_size;
        if data.len() < query_end {
            return Err("request too short for query vector".into());
        }
        let query_vector = data[HEADER_SIZE..query_end].to_vec();

        let mut offset = query_end;
        let mut posting_keys = Vec::with_capacity(num_keys as usize);
        for _ in 0..num_keys {
            if offset + 4 > data.len() {
                return Err("request truncated at key length".into());
            }
            let key_len =
                u32::from_le_bytes(data[offset..offset + 4].try_into().unwrap()) as usize;
            offset += 4;
            if offset + key_len > data.len() {
                return Err("request truncated at key data".into());
            }
            posting_keys.push(data[offset..offset + key_len].to_vec());
            offset += key_len;
        }

        Ok(VectorSearchRequest {
            dim,
            top_n,
            value_type,
            meta_data_size,
            query_vector,
            posting_keys,
        })
    }
}

impl VectorSearchResponse {
    /// Encode into the binary protocol.
    ///
    /// Layout:
    /// ```text
    /// [magic:4][version:4][num_results:4]
    /// [vid1:8][dist1:4] [vid2:8][dist2:4] ...
    /// ```
    pub fn encode(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(12 + self.results.len() * 12);
        buf.extend_from_slice(&MAGIC.to_le_bytes());
        buf.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
        buf.extend_from_slice(&(self.results.len() as u32).to_le_bytes());
        for r in &self.results {
            buf.extend_from_slice(&r.vector_id.to_le_bytes());
            buf.extend_from_slice(&r.distance.to_le_bytes());
        }
        buf
    }
}

// ---------------------------------------------------------------------------
// Distance functions
// ---------------------------------------------------------------------------

/// L2 squared distance for UInt8 / Int8 vectors.
#[inline]
fn l2_distance_u8(a: &[u8], b: &[u8]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum: i32 = 0;
    for i in 0..a.len() {
        let diff = a[i] as i32 - b[i] as i32;
        sum += diff * diff;
    }
    sum as f32
}

/// L2 squared distance for Float32 vectors (stored as little-endian bytes).
#[inline]
fn l2_distance_f32(a: &[u8], b: &[u8]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    debug_assert!(a.len() % 4 == 0);
    let dim = a.len() / 4;
    let mut sum: f32 = 0.0;
    for i in 0..dim {
        let off = i * 4;
        let av = f32::from_le_bytes(a[off..off + 4].try_into().unwrap());
        let bv = f32::from_le_bytes(b[off..off + 4].try_into().unwrap());
        let diff = av - bv;
        sum += diff * diff;
    }
    sum
}

// ---------------------------------------------------------------------------
// Core processing
// ---------------------------------------------------------------------------

/// Process fetched posting data: decode vectors, compute distances, return
/// deduplicated top-N candidates.
pub fn process_postings(
    req: &VectorSearchRequest,
    posting_data: &[(Vec<u8>, Vec<u8>)], // (key, value) pairs
) -> VectorSearchResponse {
    let value_size: usize = match req.value_type {
        0 | 1 => 1,
        3 => 4,
        _ => 1,
    };

    let vector_data_size = req.dim as usize * value_size;
    let vector_info_size = req.meta_data_size as usize + vector_data_size;

    let dist_fn: fn(&[u8], &[u8]) -> f32 = match req.value_type {
        0 | 1 => l2_distance_u8,
        3 => l2_distance_f32,
        _ => l2_distance_u8,
    };

    let mut candidates: Vec<VectorSearchResult> = Vec::new();
    let mut seen = HashSet::new();

    for (_key, value) in posting_data {
        if value.len() < vector_info_size {
            continue;
        }

        let num_vectors = value.len() / vector_info_size;
        for i in 0..num_vectors {
            let offset = i * vector_info_size;
            if offset + vector_info_size > value.len() {
                break;
            }

            // VID size = meta_data_size - 1 (1 byte for version).
            let vid_size = req.meta_data_size as usize - 1;
            let vector_id: i64 = if vid_size == 4 {
                // SizeType = int32
                let b: [u8; 4] = match value[offset..offset + 4].try_into() {
                    Ok(b) => b,
                    Err(_) => continue,
                };
                i32::from_le_bytes(b) as i64
            } else {
                // SizeType = int64
                let b: [u8; 8] = match value[offset..offset + 8].try_into() {
                    Ok(b) => b,
                    Err(_) => continue,
                };
                i64::from_le_bytes(b)
            };

            // Deduplicate within this coprocessor invocation.
            if !seen.insert(vector_id) {
                continue;
            }

            let vec_start = offset + req.meta_data_size as usize;
            let vec_end = vec_start + vector_data_size;
            if vec_end > value.len() {
                break;
            }

            let distance = dist_fn(&req.query_vector, &value[vec_start..vec_end]);
            candidates.push(VectorSearchResult {
                vector_id,
                distance,
            });
        }
    }

    // Sort ascending by distance.
    candidates.sort_by(|a, b| {
        a.distance
            .partial_cmp(&b.distance)
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    candidates.truncate(req.top_n as usize);

    VectorSearchResponse {
        results: candidates,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_request_bytes(
        dim: u32,
        top_n: u32,
        value_type: u32,
        meta_data_size: u32,
        query: &[u8],
        keys: &[&[u8]],
    ) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(&MAGIC.to_le_bytes());
        buf.extend_from_slice(&PROTOCOL_VERSION.to_le_bytes());
        buf.extend_from_slice(&dim.to_le_bytes());
        buf.extend_from_slice(&top_n.to_le_bytes());
        buf.extend_from_slice(&value_type.to_le_bytes());
        buf.extend_from_slice(&meta_data_size.to_le_bytes());
        buf.extend_from_slice(&(keys.len() as u32).to_le_bytes());
        buf.extend_from_slice(query);
        for k in keys {
            buf.extend_from_slice(&(k.len() as u32).to_le_bytes());
            buf.extend_from_slice(k);
        }
        buf
    }

    #[test]
    fn test_roundtrip() {
        // meta_data_size=5: 4-byte VID (int32) + 1-byte version
        let data = make_request_bytes(4, 2, 0, 5, &[0, 0, 0, 0], &[b"key1", b"key2"]);
        let req = VectorSearchRequest::decode(&data).unwrap();
        assert_eq!(req.dim, 4);
        assert_eq!(req.top_n, 2);
        assert_eq!(req.meta_data_size, 5);
        assert_eq!(req.posting_keys.len(), 2);

        // Build a fake posting: 2 vectors, dim=4, meta=5 (4 VID + 1 version)
        let mut posting = Vec::new();
        // vector 0: VID=42 (i32), version=0, data=[1,2,3,4]
        posting.extend_from_slice(&42i32.to_le_bytes());
        posting.push(0);
        posting.extend_from_slice(&[1, 2, 3, 4]);
        // vector 1: VID=99 (i32), version=0, data=[10,10,10,10]
        posting.extend_from_slice(&99i32.to_le_bytes());
        posting.push(0);
        posting.extend_from_slice(&[10, 10, 10, 10]);

        let kv = vec![(b"key1".to_vec(), posting)];
        let resp = process_postings(&req, &kv);
        assert_eq!(resp.results.len(), 2);
        // distance to [0,0,0,0]: vec [1,2,3,4] → 1+4+9+16=30
        assert_eq!(resp.results[0].vector_id, 42);
        assert_eq!(resp.results[0].distance, 30.0);
        // vec [10,10,10,10] → 400
        assert_eq!(resp.results[1].vector_id, 99);
        assert_eq!(resp.results[1].distance, 400.0);

        let encoded = resp.encode();
        assert_eq!(encoded.len(), 12 + 2 * 12);
    }
}
