//! What a `relay` call hands over beside the kind of agent: the brief it is started on, the
//! images sent with it, and the names its inputs are shown under.

use std::collections::HashSet;
use std::ffi::{OsStr, OsString};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use serde_json::Value;

use assistd_ipc::attachment::{LoadImageError, load_image_attachment};
use assistd_ipc::{Access, Attachment, RelayStepPlan};
use assistd_tools::policy::on_blocking_pool;
use assistd_tools::{FileScope, MountedInput, TurnContext};
use assistd_utils::path::{free_name, is_plain_file_name};

/// Leads the `attachments` entry that names an image the user sent with the turn.
pub(crate) const USER_IMAGE_PREFIX: &str = "user:";

/// Most images one brief may carry.
const MAX_BRIEF_IMAGES: usize = 4;

/// What an agent is started on: a few words naming the work, the task as its first
/// message, and the images sent with it.
#[derive(Debug)]
pub(crate) struct Brief {
    pub(super) description: String,
    pub(super) task: String,
    images: Vec<ImageSource>,
}

/// Where one image of a brief comes from.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ImageSource {
    /// The image the user sent with the turn at this position, counted from 1.
    User(NonZeroUsize),
    File(PathBuf),
}

/// An input as a call names it, before every input has a name of its own.
#[derive(Debug)]
struct RequestedInput {
    source: PathBuf,
    shown_as: Option<OsString>,
}

impl Brief {
    /// Refuses a blank `task` or `description`, and `attachments` that are not at most
    /// [`MAX_BRIEF_IMAGES`] of `user:N` or an absolute or `~/` path as `scope` reads one.
    pub(super) fn parse(args: &Value, scope: &FileScope) -> Result<Self, String> {
        Ok(Self {
            task: required_text(args, "task")?,
            description: required_text(args, "description")?,
            images: parse_images(args, scope)?,
        })
    }

    /// A brief that carries no image.
    pub(super) fn of(description: String, task: String) -> Self {
        Self {
            description,
            task,
            images: Vec::new(),
        }
    }

    /// This brief's task and images under `description`, as one item of a map is handed it.
    pub(super) fn for_item(&self, description: String) -> Self {
        Self {
            description,
            task: self.task.clone(),
            images: self.images.clone(),
        }
    }

    pub(super) fn has_images(&self) -> bool {
        !self.images.is_empty()
    }

    /// The files the brief's images are read from, as its agent names them.
    pub(super) fn image_files(&self) -> impl Iterator<Item = &Path> {
        self.images.iter().filter_map(|source| match source {
            ImageSource::File(path) => Some(path.as_path()),
            ImageSource::User(_) => None,
        })
    }

    /// The brief as a plan's step run by an agent of the kind named `agent` and handed
    /// the reports of the steps `after` numbers.
    pub(super) fn planned(&self, agent: &str, after: Vec<u32>) -> RelayStepPlan {
        RelayStepPlan {
            description: self.description.clone(),
            task: self.task.clone(),
            agent: agent.to_owned(),
            after,
            map: None,
        }
    }

    /// The brief's images, read from `turn` and from the files its agent names, with
    /// each file read as an access. Errors name the entry that is not an image the brief
    /// can carry.
    pub(super) async fn load_images(
        &self,
        turn: &TurnContext,
    ) -> Result<(Vec<Attachment>, Vec<Access>), String> {
        let scope = turn.file_scope();
        let mut images = Vec::with_capacity(self.images.len());
        let mut read = Vec::new();
        for source in &self.images {
            match source {
                ImageSource::User(position) => {
                    let sent = turn.user_images();
                    let image = sent.get(position.get() - 1).ok_or_else(|| {
                        format!(
                            "`attachments` names {USER_IMAGE_PREFIX}{position}, but the user \
                             sent {} image(s) with this turn",
                            sent.len()
                        )
                    })?;
                    images.push(image.clone());
                }
                ImageSource::File(path) => {
                    let image = load_image(path, &scope)
                        .await
                        .map_err(|error| format!("`attachments`: {}", error.user_message()))?;
                    images.push(image);
                    read.push(Access::Read(path.clone()));
                }
            }
        }
        Ok((images, read))
    }
}

impl RequestedInput {
    fn parse(input: &Value, scope: &FileScope) -> Result<Self, String> {
        let (raw, shown_as) = match input {
            Value::String(path) => (path.as_str(), None),
            Value::Object(fields) => {
                let path = fields
                    .get("path")
                    .and_then(Value::as_str)
                    .ok_or("an input object needs `path`, and may name the input with `as`")?;
                (path, fields.get("as").filter(|name| !name.is_null()))
            }
            _ => return Err("each input must be a path or a {\"path\", \"as\"} object".into()),
        };
        let source = scope
            .absolute_path(raw)
            .ok_or_else(|| format!("input {raw:?} must be an absolute or ~/ path"))?;
        let shown_as = shown_as
            .map(|name| {
                name.as_str()
                    .map(OsString::from)
                    .filter(|name| is_plain_file_name(name))
                    .ok_or_else(|| {
                        format!("`as` of input {raw:?} must be a plain file name (got {name})")
                    })
            })
            .transpose()?;
        Ok(Self { source, shown_as })
    }
}

/// The `inputs` of a step's `args`, each a path as `scope` reads one or a `{"path", "as"}`
/// object, under names that differ: its `as`, else its file name, prefixed with its
/// directory's name when another input has the same one.
pub(super) fn parse_inputs(args: &Value, scope: &FileScope) -> Result<Vec<MountedInput>, String> {
    let Some(inputs) = args.get("inputs").filter(|inputs| !inputs.is_null()) else {
        return Ok(Vec::new());
    };
    let requested = inputs
        .as_array()
        .ok_or("`inputs` must be an array of paths")?
        .iter()
        .map(|input| RequestedInput::parse(input, scope))
        .collect::<Result<Vec<_>, _>>()?;
    named(requested)
}

/// Show `source` among `inputs` too, under its file name or the first free name after it.
pub(super) fn show_also(inputs: &mut Vec<MountedInput>, source: PathBuf) {
    let Some(name) = source.file_name() else {
        return;
    };
    let taken: HashSet<&OsStr> = inputs.iter().map(|input| input.name.as_os_str()).collect();
    let name = free_name(name.to_os_string(), |name| taken.contains(name));
    inputs.push(MountedInput { source, name });
}

/// Every one of `requested` under a name no other has. Refuses two inputs given one `as`
/// and an input with neither an `as` nor a file name.
fn named(requested: Vec<RequestedInput>) -> Result<Vec<MountedInput>, String> {
    let mut taken: HashSet<OsString> = HashSet::new();
    for chosen in requested.iter().filter_map(|input| input.shown_as.as_ref()) {
        if !taken.insert(chosen.clone()) {
            return Err(format!("more than one input is shown `as` {chosen:?}"));
        }
    }
    let file_names: Vec<&OsStr> = requested
        .iter()
        .filter(|input| input.shown_as.is_none())
        .filter_map(|input| input.source.file_name())
        .collect();
    let shared = |name: &OsStr| {
        taken.contains(name) || file_names.iter().filter(|other| **other == name).count() > 1
    };
    let mut names = Vec::with_capacity(requested.len());
    for input in &requested {
        let name = match &input.shown_as {
            Some(chosen) => chosen.clone(),
            None => {
                let file_name = input.source.file_name().ok_or_else(|| {
                    format!(
                        "input {} has no file name: name it with `as`",
                        input.source.display()
                    )
                })?;
                let preferred = if shared(file_name) {
                    with_directory_name(&input.source, file_name)
                } else {
                    file_name.to_os_string()
                };
                free_name(preferred, |name| {
                    taken.contains(name) || names.iter().any(|given| given == name)
                })
            }
        };
        names.push(name);
    }
    Ok(requested
        .into_iter()
        .zip(names)
        .map(|(input, name)| MountedInput {
            source: input.source,
            name,
        })
        .collect())
}

/// `file_name` after the name of the directory `source` is in, as in `app-src`; alone
/// when that directory has no name.
fn with_directory_name(source: &Path, file_name: &OsStr) -> OsString {
    let Some(directory) = source.parent().and_then(Path::file_name) else {
        return file_name.to_os_string();
    };
    let mut name = directory.to_os_string();
    name.push("-");
    name.push(file_name);
    name
}

fn required_text(args: &Value, field: &str) -> Result<String, String> {
    args.get(field)
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .map(str::to_owned)
        .ok_or_else(|| format!("`{field}` (non-empty string) is required"))
}

fn parse_images(args: &Value, scope: &FileScope) -> Result<Vec<ImageSource>, String> {
    let Some(attachments) = args.get("attachments").filter(|images| !images.is_null()) else {
        return Ok(Vec::new());
    };
    let not_images = || {
        format!(
            "`attachments` must be an array of image file paths and \
             \"{USER_IMAGE_PREFIX}N\" entries"
        )
    };
    let attachments = attachments.as_array().ok_or_else(not_images)?;
    if attachments.len() > MAX_BRIEF_IMAGES {
        return Err(format!(
            "`attachments` may hold at most {MAX_BRIEF_IMAGES} images (got {})",
            attachments.len()
        ));
    }
    attachments
        .iter()
        .map(|image| {
            let raw = image.as_str().ok_or_else(not_images)?;
            if let Some(position) = raw.strip_prefix(USER_IMAGE_PREFIX) {
                return position.parse().map(ImageSource::User).map_err(|_| {
                    format!(
                        "attachment {raw:?} must count the user's images from 1, as in \
                         \"{USER_IMAGE_PREFIX}1\""
                    )
                });
            }
            scope
                .absolute_path(raw)
                .map(ImageSource::File)
                .ok_or_else(|| {
                    format!(
                        "attachment {raw:?} must be an absolute or ~/ path, or \
                         \"{USER_IMAGE_PREFIX}N\""
                    )
                })
        })
        .collect()
}

/// The image `path` names for an agent whose paths resolve in `scope`.
async fn load_image(path: &Path, scope: &FileScope) -> Result<Attachment, LoadImageError> {
    let shown_path = || path.display().to_string();
    let (scope, named) = (scope.clone(), path.to_path_buf());
    let held = on_blocking_pool(move || scope.open_input(&named))
        .await
        .map_err(|source| LoadImageError::Io {
            path: shown_path(),
            source,
        })?;
    let (image, _bytes) = load_image_attachment(&held.held_path())
        .await
        .map_err(|error| error.at_path(shown_path()))?;
    Ok(image)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn names(inputs: &[MountedInput]) -> Vec<&str> {
        inputs
            .iter()
            .map(|input| input.name.to_str().unwrap())
            .collect()
    }

    #[test]
    fn inputs_sharing_a_file_name_are_shown_under_their_directorys_name_and_an_as_is_kept() {
        let args = json!({"inputs": [
            "/home/me/app/src",
            "/home/me/lib/src",
            "/srv/app/src",
            {"path": "/etc/app/config.toml", "as": "notes"},
            "/home/me/notes",
            "/home/me/README.md",
        ]});

        let inputs = parse_inputs(&args, &FileScope::Host).unwrap();

        assert_eq!(
            names(&inputs),
            [
                "app-src",
                "lib-src",
                "app-src-2",
                "notes",
                "me-notes",
                "README.md"
            ]
        );
        assert_eq!(inputs[2].source, Path::new("/srv/app/src"));
    }

    #[test]
    fn an_as_that_is_not_one_file_name_or_is_given_twice_is_refused() {
        for name in ["../up", "a/b", "..", ""] {
            let args = json!({"inputs": [{"path": "/home/me/a", "as": name}]});
            assert!(parse_inputs(&args, &FileScope::Host).is_err(), "{name:?}");
        }
        let twice = json!({"inputs": [
            {"path": "/home/me/a", "as": "x"},
            {"path": "/home/me/b", "as": "x"},
        ]});
        assert!(parse_inputs(&twice, &FileScope::Host).is_err());
    }
}
