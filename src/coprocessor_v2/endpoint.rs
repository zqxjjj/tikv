// Copyright 2021 TiKV Project Authors. Licensed under Apache-2.0.

use std::{future::Future, sync::Arc};

use api_version::KvFormat;
use coprocessor_plugin_api::*;
use kvproto::kvrpcpb;
use semver::VersionReq;

use super::{
    config::Config, plugin_registry::PluginRegistry, raw_storage_impl::RawStorageImpl,
    vector_search,
};
use crate::storage::{self, Engine, Storage, lock_manager::LockManager};

#[allow(clippy::large_enum_variant)]
enum CoprocessorError {
    RegionError(kvproto::errorpb::Error),
    Other(String),
}

/// A pool to build and run Coprocessor request handlers.
#[derive(Clone)]
pub struct Endpoint {
    plugin_registry: Option<Arc<PluginRegistry>>,
}

impl tikv_util::AssertSend for Endpoint {}

impl Endpoint {
    pub fn new(copr_cfg: &Config) -> Self {
        let plugin_registry =
            copr_cfg
                .coprocessor_plugin_directory
                .as_ref()
                .map(|plugin_directory| {
                    let mut plugin_registry = PluginRegistry::new();

                    if let Err(err) = plugin_registry.start_hot_reloading(plugin_directory) {
                        warn!(
                            "unable to start hot-reloading for coprocessor plugins.";
                            "coprocessor_directory" => plugin_directory.display(),
                            "error" => ?err
                        );
                    }

                    Arc::new(plugin_registry)
                });

        Self { plugin_registry }
    }

    /// Handles a request to the coprocessor framework.
    ///
    /// Each request is dispatched to the corresponding coprocessor plugin based
    /// on it's `copr_name` field. A plugin with a matching name must be loaded
    /// by TiKV, otherwise an error is returned.
    ///
    /// The built-in "vector_search" handler is checked first, before plugin
    /// lookup, to support SPANN vector search push-down without requiring an
    /// external plugin.
    #[inline]
    pub fn handle_request<E: Engine, L: LockManager, F: KvFormat>(
        &self,
        storage: &Storage<E, L, F>,
        req: kvrpcpb::RawCoprocessorRequest,
    ) -> impl Future<Output = kvrpcpb::RawCoprocessorResponse> {
        // For vector search: decode request & start storage read synchronously
        // (borrows storage briefly), then hand off owned futures to async block.
        if req.copr_name == "vector_search" {
            let decode_result = vector_search::VectorSearchRequest::decode(&req.data);
            let storage_fut = decode_result.as_ref().ok().map(|sr| {
                let ctx = req.get_context().clone();
                let keys = sr.posting_keys.clone();
                storage.raw_batch_get(ctx, String::new(), keys)
            });

            return futures::future::Either::Left(async move {
                let mut response = kvrpcpb::RawCoprocessorResponse::default();

                let search_req = match decode_result {
                    Ok(r) => r,
                    Err(e) => {
                        response.set_error(e);
                        return response;
                    }
                };

                match storage_fut.unwrap().await {
                    Ok(batch_result) => {
                        let posting_data: Vec<(Vec<u8>, Vec<u8>)> = batch_result
                            .into_iter()
                            .filter_map(|r| r.ok())
                            .collect();
                        let resp =
                            vector_search::process_postings(&search_req, &posting_data);
                        response.set_data(resp.encode());
                    }
                    Err(e) => {
                        response.set_error(format!("storage error: {}", e));
                    }
                }

                response
            });
        }

        // Plugin path (fully synchronous).
        let mut response = kvrpcpb::RawCoprocessorResponse::default();
        let coprocessor_result = self.handle_request_impl(storage, req);
        match coprocessor_result {
            Ok(data) => response.set_data(data),
            Err(CoprocessorError::RegionError(region_err)) => {
                response.set_region_error(region_err)
            }
            Err(CoprocessorError::Other(o)) => response.set_error(o),
        }
        futures::future::Either::Right(std::future::ready(response))
    }

    #[inline]
    fn handle_request_impl<E: Engine, L: LockManager, F: KvFormat>(
        &self,
        storage: &Storage<E, L, F>,
        mut req: kvrpcpb::RawCoprocessorRequest,
    ) -> Result<RawResponse, CoprocessorError> {
        let plugin_registry = self
            .plugin_registry
            .as_ref()
            .ok_or_else(|| CoprocessorError::Other("Coprocessor plugin is disabled!".to_owned()))?;

        let plugin = plugin_registry.get_plugin(&req.copr_name).ok_or_else(|| {
            CoprocessorError::Other(format!(
                "No registered coprocessor with name '{}'",
                req.copr_name
            ))
        })?;

        // Check whether the found plugin satisfies the version constraint.
        let version_req = VersionReq::parse(&req.copr_version_req)
            .map_err(|e| CoprocessorError::Other(format!("{}", e)))?;
        let plugin_version = plugin.version();

        if !version_req.matches(plugin_version) {
            return Err(CoprocessorError::Other(format!(
                "The plugin '{}' with version '{}' does not satisfy the version constraint '{}'",
                plugin.name(),
                plugin_version,
                version_req,
            )));
        }

        let raw_storage_api = RawStorageImpl::new(req.take_context(), storage);
        let ranges = req
            .take_ranges()
            .into_iter()
            .map(|range| range.start_key..range.end_key)
            .collect();

        let plugin_result = plugin.on_raw_coprocessor_request(ranges, req.data, &raw_storage_api);

        plugin_result.map_err(|err| {
            if let Some(region_err) = extract_region_error(&err) {
                CoprocessorError::RegionError(region_err)
            } else {
                CoprocessorError::Other(format!("{}", err))
            }
        })
    }
}

fn extract_region_error(error: &PluginError) -> Option<kvproto::errorpb::Error> {
    match error {
        PluginError::Other(_, other_err) => other_err
            .downcast_ref::<storage::Result<()>>()
            .and_then(storage::errors::extract_region_error::<()>),
        _ => None,
    }
}
