use super::profile::TaskProfile;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

const OVERRIDES_PATH: &str = "data/tuning/overrides.json";

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ProfileOverride {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_ctx: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub num_predict: Option<i32>,
}

impl ProfileOverride {
    pub fn merge_over(&self, specific: &Self) -> Self {
        Self {
            num_ctx: specific.num_ctx.or(self.num_ctx),
            temperature: specific.temperature.or(self.temperature),
            num_predict: specific.num_predict.or(self.num_predict),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OverrideStore {
    pub per_model_profile: HashMap<String, ProfileOverride>,
    pub per_profile: HashMap<String, ProfileOverride>,
}

fn model_profile_key(model_name: &str, profile: TaskProfile) -> String {
    format!("{}::{}", model_name, profile.label())
}

fn model_key_prefix(model_name: &str) -> String {
    format!("{}::", model_name)
}

fn tmp_path_for(path: &Path) -> PathBuf {
    let mut os_str = path.as_os_string().to_os_string();
    os_str.push(".tmp");
    PathBuf::from(os_str)
}

fn bak_path_for(path: &Path) -> PathBuf {
    let mut os_str = path.as_os_string().to_os_string();
    os_str.push(".bak");
    PathBuf::from(os_str)
}

fn try_read_store(path: &Path) -> Option<OverrideStore> {
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str::<OverrideStore>(&raw).ok()
}

impl OverrideStore {
    pub fn load_or_init() -> Self {
        let path = PathBuf::from(OVERRIDES_PATH);
        let tmp_path = tmp_path_for(&path);
        let bak_path = bak_path_for(&path);

        if path.exists() {
            if tmp_path.exists() {
                let _ = fs::remove_file(&tmp_path);
            }
            if bak_path.exists() {
                let _ = fs::remove_file(&bak_path);
            }
            if let Some(store) = try_read_store(&path) {
                return store;
            }
        } else if bak_path.exists() {
            if let Some(store) = try_read_store(&bak_path) {
                let _ = fs::rename(&bak_path, &path);
                return store;
            }
            let _ = fs::remove_file(&bak_path);
        } else if tmp_path.exists() {
            if let Some(store) = try_read_store(&tmp_path) {
                let _ = fs::rename(&tmp_path, &path);
                return store;
            }
            let _ = fs::remove_file(&tmp_path);
        }

        Self::default()
    }

    pub fn save(&self) -> Result<()> {
        let path = PathBuf::from(OVERRIDES_PATH);
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).with_context(|| {
                    format!(
                        "Не удалось создать директорию переопределений: {}",
                        parent.display()
                    )
                })?;
            }
        }

        let json = serde_json::to_string_pretty(self)?;
        let tmp_path = tmp_path_for(&path);
        let bak_path = bak_path_for(&path);

        fs::write(&tmp_path, json).with_context(|| {
            format!(
                "Не удалось записать временный файл переопределений: {}",
                tmp_path.display()
            )
        })?;

        if bak_path.exists() {
            let _ = fs::remove_file(&bak_path);
        }

        if path.exists() {
            fs::rename(&path, &bak_path).with_context(|| {
                format!(
                    "Не удалось создать резервную копию файла переопределений: {}",
                    path.display()
                )
            })?;
        }

        if let Err(err) = fs::rename(&tmp_path, &path) {
            if bak_path.exists() && !path.exists() {
                let _ = fs::rename(&bak_path, &path);
            }
            return Err(err).with_context(|| {
                format!(
                    "Не удалось переместить временный файл переопределений в {}",
                    path.display()
                )
            });
        }

        if bak_path.exists() {
            let _ = fs::remove_file(&bak_path);
        }

        Ok(())
    }

    pub fn set_override(
        &mut self,
        model_name: Option<&str>,
        profile: TaskProfile,
        ov: ProfileOverride,
    ) -> Result<()> {
        match model_name {
            Some(m) => {
                self.per_model_profile
                    .insert(model_profile_key(m, profile), ov);
            }
            None => {
                self.per_profile.insert(profile.label().to_string(), ov);
            }
        }
        self.save()
    }

    pub fn clear_override(
        &mut self,
        model_name: Option<&str>,
        profile: Option<TaskProfile>,
    ) -> Result<usize> {
        let mut removed = 0;
        match (model_name, profile) {
            (Some(m), Some(p)) => {
                if self
                    .per_model_profile
                    .remove(&model_profile_key(m, p))
                    .is_some()
                {
                    removed += 1;
                }
            }
            (Some(m), None) => {
                let prefix = model_key_prefix(m);
                let before = self.per_model_profile.len();
                self.per_model_profile
                    .retain(|k, _| !k.starts_with(&prefix));
                removed += before.saturating_sub(self.per_model_profile.len());
            }
            (None, Some(p)) => {
                if self.per_profile.remove(p.label()).is_some() {
                    removed += 1;
                }
            }
            (None, None) => {
                removed += self.per_model_profile.len() + self.per_profile.len();
                self.per_model_profile.clear();
                self.per_profile.clear();
            }
        }

        if removed > 0 {
            self.save()?;
        }
        Ok(removed)
    }

    pub fn effective_for(&self, model_name: &str, profile: TaskProfile) -> Option<ProfileOverride> {
        let model_key = model_profile_key(model_name, profile);
        let base_prof = self.per_profile.get(profile.label());
        let specific = self.per_model_profile.get(&model_key);

        match (base_prof, specific) {
            (None, None) => None,
            (Some(b), None) => Some(b.clone()),
            (None, Some(s)) => Some(s.clone()),
            (Some(b), Some(s)) => Some(b.merge_over(s)),
        }
    }
}
