//! Photos library access through PhotoKit. Deleting moves the photo to Recently Deleted, and macOS
//! shows its own confirmation dialog first. Never touch files inside the .photoslibrary directly:
//! that corrupts the library and iCloud never learns about it.

use std::{collections::HashSet, path::Path};

use block2::RcBlock;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::{NSArray, NSString};
use objc2_photos::{PHAsset, PHAssetChangeRequest, PHFetchOptions, PHFetchResult, PHPhotoLibrary};

/// PhotoKit local identifier for a library original: `.../originals/0/<UUID>.png` -> `<UUID>/L0/001`.
/// An identifier the scanner stored (`photos_id`, iCloud-only screenshots) is passed through.
fn local_id(file: &str) -> Option<String> {
    if file.ends_with("/L0/001") && !file.starts_with('/') {
        return Some(file.to_string());
    }
    let path = Path::new(file);
    let in_library = path.components().any(|c| c.as_os_str().to_string_lossy().ends_with(".photoslibrary"));
    let stem = path.file_stem()?.to_str()?;
    let is_uuid = stem.len() == 36 && stem.chars().all(|c| c.is_ascii_hexdigit() || c == '-');
    (in_library && is_uuid).then(|| format!("{stem}/L0/001"))
}

fn fetch(ids: &[String]) -> Retained<PHFetchResult<PHAsset>> {
    let ids: Vec<_> = ids.iter().map(|id| NSString::from_str(id)).collect();
    // Hidden photos are left out by default; they are still in the library, not deleted.
    let options = unsafe { PHFetchOptions::new() };
    unsafe { options.setIncludeHiddenAssets(true) };
    unsafe { PHAsset::fetchAssetsWithLocalIdentifiers_options(&NSArray::from_retained_slice(&ids), Some(&options)) }
}

/// Per file: Some(true) still in the library, Some(false) gone (deleted), None not a Photos-library
/// original. One PhotoKit query for all files.
pub fn library_state(files: &[&str]) -> Vec<Option<bool>> {
    let ids: Vec<Option<String>> = files.iter().map(|f| local_id(f)).collect();
    let assets = fetch(&ids.iter().flatten().cloned().collect::<Vec<_>>());
    let found: HashSet<String> =
        (0..unsafe { assets.count() }).map(|i| unsafe { assets.objectAtIndex(i).localIdentifier() }.to_string()).collect();
    ids.into_iter().map(|id| id.map(|id| found.contains(&id))).collect()
}

/// Move the photos to Recently Deleted in one change, so macOS asks once for all of them.
/// Blocks until the user answers the macOS dialog. macOS always shows it: no API skips it.
/// Returns how many photos it moved: photos already gone are not counted.
pub fn delete(files: &[&str]) -> Result<usize, String> {
    let ids: Vec<String> = files.iter().filter_map(|f| local_id(f)).collect();
    let assets = fetch(&ids);
    let found = unsafe { assets.count() };
    if found == 0 {
        return Err("no photo left to delete in Photos".into());
    }
    let change = RcBlock::new(move || unsafe { PHAssetChangeRequest::deleteAssets(ProtocolObject::from_ref(&*assets)) });
    unsafe { PHPhotoLibrary::sharedPhotoLibrary().performChangesAndWait_error(RcBlock::as_ptr(&change)) }
        .map(|()| found)
        .map_err(|e| e.localizedDescription().to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_id_only_for_library_originals() {
        let lib = "/Users/x/Pictures/Photos Library.photoslibrary/originals/0/0A1B2C3D-0000-4000-8000-0123456789AB.png";
        assert_eq!(local_id(lib).as_deref(), Some("0A1B2C3D-0000-4000-8000-0123456789AB/L0/001"));
        assert_eq!(local_id("/Users/x/Pictures/Screenshots/Screenshot 2026-01-02 030405.png"), None);
        assert_eq!(local_id("/Users/x/Pictures/Photos Library.photoslibrary/originals/0/notauuid.png"), None);
        assert_eq!(local_id("0A1B2C3D-0000-4000-8000-0123456789AB/L0/001").as_deref(), Some("0A1B2C3D-0000-4000-8000-0123456789AB/L0/001"));
    }
}
