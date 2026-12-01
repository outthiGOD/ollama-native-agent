use super::profile::TaskProfile;
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;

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

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct OverrideStore {
    pub per_model_profile: HashMap<String, ProfileOverride>,
    pub per_profile: HashMap<String, ProfileOverride>,
}

impl OverrideStore {
    pub fn load_or_init() -> Self {
        let path = PathBuf::from(OVERRIDES_PATH);
        if let Ok(raw) = fs::read_to_string(&path) {
            if let Ok(store) = serde_json::from_str::<Self>(&raw) {
                return store;
            }
        }
        Self::default()
    }

    pub fn save(&self) -> Result<()> {
        let path = PathBuf::from(OVERRIDES_PATH);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).with_context(|| {
                format!(
                    "Не удалось создать директорию переопределений: {}",
                    parent.display()
                )
            })?;
        }
        let json = serde_json::to_string_pretty(self)?;
        fs::write(&path, json).with_context(|| {
            format!(
                "Не удалось записать файл переопределений: {}",
                path.display()
            )
        })?;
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
                let key = format!("{}::{}", m, profile.label());
                self.per_model_profile.insert(key, ov);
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
                let key = format!("{}::{}", m, p.label());
                if self.per_model_profile.remove(&key).is_some() {
                    removed += 1;
                }
            }
            (Some(m), None) => {
                let prefix = format!("{}::", m);
                let keys: Vec<String> = self
                    .per_model_profile
                    .keys()
                    .filter(|k| k.starts_with(&prefix))
                    .cloned()
                    .collect();
                for k in keys {
                    if self.per_model_profile.remove(&k).is_some() {
                        removed += 1;
                    }
                }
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
        let model_key = format!("{}::{}", model_name, profile.label());
        let base_prof = self.per_profile.get(profile.label()).cloned();
        let specific = self.per_model_profile.get(&model_key).cloned();

        match (base_prof, specific) {
            (None, None) => None,
            (Some(b), None) => Some(b),
            (None, Some(s)) => Some(s),
            (Some(b), Some(s)) => Some(ProfileOverride {
                num_ctx: s.num_ctx.or(b.num_ctx),
                temperature: s.temperature.or(b.temperature),
                num_predict: s.num_predict.or(b.num_predict),
            }),
        }
    }
}
