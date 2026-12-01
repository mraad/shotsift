//! Photos library access through PhotoKit. Deleting moves the photo to Recently Deleted, and macOS
//! shows its own confirmation dialog first. Never touch files inside the .photoslibrary directly:
//! that corrupts the library and iCloud never learns about it.

use std::path::Path;

use block2::RcBlock;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSArray, NSString};
use objc2_photos::{PHAsset, PHAssetChangeRequest, PHFetchResult, PHPhotoLibrary};

/// PhotoKit local identifier for a library original: `.../originals/0/<UUID>.png` -> `<UUID>/L0/001`.
pub fn local_id(file: &str) -> Option<String> {
    let path = Path::new(file);
    let in_library = path.components().any(|c| c.as_os_str().to_string_lossy().ends_with(".photoslibrary"));
    let stem = path.file_stem()?.to_str()?;
    let is_uuid = stem.len() == 36 && stem.chars().all(|c| c.is_ascii_hexdigit() || c == '-');
    (in_library && is_uuid).then(|| format!("{stem}/L0/001"))
}

fn fetch(file: &str) -> Option<Retained<PHFetchResult<PHAsset>>> {
    let ids = NSArray::from_retained_slice(&[NSString::from_str(&local_id(file)?)]);
    let assets = unsafe { PHAsset::fetchAssetsWithLocalIdentifiers_options(&ids, None) };
    (unsafe { assets.count() } > 0).then_some(assets)
}

/// Some(true) if the photo is still in the library, Some(false) if it is gone (deleted),
/// None if the file is not a Photos library original at all.
pub fn in_library(file: &str) -> Option<bool> {
    local_id(file)?;
    Some(fetch(file).is_some())
}

/// Move the photo to Recently Deleted. Blocks until the user answers the macOS dialog.
pub fn delete(file: &str) -> Result<(), String> {
    local_id(file).ok_or("not a Photos library photo")?;
    let assets = fetch(file).ok_or("already deleted from Photos")?;
    let change = RcBlock::new(move || unsafe { PHAssetChangeRequest::deleteAssets(ProtocolObject::from_ref(&*assets)) });
    unsafe { PHPhotoLibrary::sharedPhotoLibrary().performChangesAndWait_error(RcBlock::as_ptr(&change)) }
        .map_err(|e| e.localizedDescription().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_id_only_for_library_originals() {
        let lib = "/Users/x/Pictures/Photos Library.photoslibrary/originals/0/0A1B2C3D-0000-4000-8000-0123456789AB.png";
        assert_eq!(local_id(lib).as_deref(), Some("0A1B2C3D-0000-4000-8000-0123456789AB/L0/001"));
        assert_eq!(local_id("/Users/x/Pictures/Screenshots/Screenshot 2026-08-28 134157.png"), None);
        assert_eq!(local_id("/Users/x/Pictures/Photos Library.photoslibrary/originals/0/notauuid.png"), None);
    }
}
